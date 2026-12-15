#!/usr/bin/env python3
"""
disc_ocr - find CD/DVD discs in flatbed scans, rotate them upright and pull out
their text as structured data. Runs fully locally (OpenCV + RapidOCR + zbar).

Pipeline per scan image:
  1. find_discs()      locate every disc (circle) in the scan, several per image is fine
  2. normalize         crop each disc to a fixed-size square, background masked white
  3. orientation       text-line angle from the OCR detector (any angle, 0-360),
                       then 0-vs-180 decided by which way OCR reads with more confidence
  4. text zones        label (flat text), rim + hub rings (polar-unwrapped, hub also mirrored)
  5. barcodes          zbar
  6. fields            regex/heuristics -> part numbers, dates, disc no., language, ...
Outputs: upright PNG/JPG per disc, JSON per disc, discs.csv, discs.sqlite
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import logging
import math
import os
import re
import sqlite3
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

NORM = 1200                 # normalized disc diameter in px (R = 600)
R = NORM // 2
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

# Ring zones as fractions of the disc radius
HUB_BAND = (0.15, 0.40)     # clear hub / mirror band: matrix & mould codes
RIM_BAND = (0.70, 0.99)     # outer edge: curved printed text

log = logging.getLogger("disc_ocr")

# --------------------------------------------------------------------------------------
# OCR engine (one per process)
# --------------------------------------------------------------------------------------
_ENGINE = None


def get_engine(threads: int = -1):
    global _ENGINE
    if _ENGINE is None:
        from rapidocr import RapidOCR
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        _ENGINE = RapidOCR(params={
            "Global.log_level": "error",
            "Global.text_score": 0.3,
            "Det.limit_type": "max",
            "Det.limit_side_len": 1600,
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        })
    return _ENGINE


def ocr(img, det_only=False):
    """Return list of (box[4x2], text, score). det_only -> text '' / score 1."""
    eng = get_engine()
    if det_only:
        r = eng(img, use_det=True, use_cls=False, use_rec=False)
        boxes = r.boxes if r.boxes is not None else []
        return [(np.asarray(b, np.float32), "", 1.0) for b in boxes]
    r = eng(img, use_det=True, use_cls=False, use_rec=True)
    if r.boxes is None or r.txts is None:
        return []
    return [(np.asarray(b, np.float32), t, float(s)) for b, t, s in zip(r.boxes, r.txts, r.scores)]


# --------------------------------------------------------------------------------------
# 1. Disc detection
# --------------------------------------------------------------------------------------
def _bg_color(img):
    b = np.concatenate([img[:4].reshape(-1, 3), img[-4:].reshape(-1, 3),
                        img[:, :4].reshape(-1, 3), img[:, -4:].reshape(-1, 3)])
    return np.median(b, axis=0)


def _circle_scores(gray, bgdist, cx, cy, r, n=180):
    """edge support around the circumference and 'outside looks like background' ratio."""
    h, w = gray.shape
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(t), np.sin(t)

    def sample(arr, rr):
        x = np.clip((cx + rr * c).astype(int), 0, w - 1)
        y = np.clip((cy + rr * s).astype(int), 0, h - 1)
        inside = (cx + rr * c >= 0) & (cx + rr * c < w) & (cy + rr * s >= 0) & (cy + rr * s < h)
        return arr[y, x].astype(np.float32), inside

    g_in, ok1 = sample(gray, r * 0.97)
    g_out, ok2 = sample(gray, r * 1.03)
    edge = np.abs(g_in - g_out) > 12
    d_out, ok3 = sample(bgdist, r * 1.06)
    d_in, _ = sample(bgdist, r * 0.93)
    valid = ok1 & ok2
    if valid.sum() < n * 0.4:
        return 0.0, 0.0
    support = edge[valid].mean()
    v3 = ok3 & valid
    # outside of the disc should look like background (or be off-image)
    outside_bg = ((d_out < 40) | ~ok3)[valid].mean()
    inside_fg = (d_in >= 25)[valid].mean()
    return float(support), float(outside_bg * 0.7 + inside_fg * 0.3) if v3.any() else float(outside_bg)


def _refine_circle(gray_full, cx, cy, r, n=360):
    """Least-squares refine using strongest radial edge near r along n spokes."""
    h, w = gray_full.shape
    g = cv2.GaussianBlur(gray_full, (5, 5), 0).astype(np.float32)
    rs = np.linspace(r * 0.94, r * 1.06, 48)
    pts = []
    for t in np.linspace(0, 2 * np.pi, n, endpoint=False):
        xs, ys = cx + rs * np.cos(t), cy + rs * np.sin(t)
        ok = (xs >= 1) & (xs < w - 1) & (ys >= 1) & (ys < h - 1)
        if ok.sum() < len(rs) * 0.8:
            continue
        prof = cv2.remap(g, xs.astype(np.float32).reshape(1, -1), ys.astype(np.float32).reshape(1, -1),
                         cv2.INTER_LINEAR).ravel()
        d = np.abs(np.diff(prof))
        i = int(np.argmax(d))
        if d[i] > 10:
            pts.append((xs[i], ys[i]))
    if len(pts) < 30:
        return cx, cy, r
    P = np.array(pts)
    for _ in range(3):  # algebraic circle fit with outlier rejection
        A = np.c_[2 * P[:, 0], 2 * P[:, 1], np.ones(len(P))]
        b = (P ** 2).sum(1)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        ncx, ncy = sol[0], sol[1]
        nr = math.sqrt(max(sol[2] + ncx ** 2 + ncy ** 2, 1))
        res = np.abs(np.hypot(P[:, 0] - ncx, P[:, 1] - ncy) - nr)
        keep = res < max(2.0, np.percentile(res, 75) * 2)
        if keep.sum() < 30:
            break
        P = P[keep]
    if abs(nr - r) > 0.05 * r or math.hypot(ncx - cx, ncy - cy) > 0.05 * r:
        return cx, cy, r
    return float(ncx), float(ncy), float(nr)


def find_discs(img, dpi=None, max_discs=12):
    """Return list of (cx, cy, r) in full-image pixels, sorted top-left to bottom-right."""
    H, W = img.shape[:2]
    scale = 700.0 / max(H, W)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img.copy()
    if scale >= 1:
        scale = 1.0
    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bg = _bg_color(small)
    bgdist = np.linalg.norm(small.astype(np.float32) - bg, axis=2)

    if dpi and dpi > 50:
        r_cd = 60.0 / 25.4 * dpi * scale     # 120 mm disc
        rmin, rmax = int(r_cd * 0.55), int(r_cd * 1.12)  # allows 80 mm mini discs
        rmax = min(rmax, int(max(sh, sw) * 0.75))
    else:
        rmin, rmax = int(min(sh, sw) * 0.12), int(max(sh, sw) * 0.6)
    rmin = max(rmin, 20)

    blur = cv2.GaussianBlur(gray, (5, 5), 1.5)
    cands = []
    for p2 in (40, 25):
        cs = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1, minDist=8, param1=100, param2=p2,
                              minRadius=rmin, maxRadius=rmax)
        if cs is not None:
            cands += [tuple(c) for c in cs[0][:200]]
        if len(cands) > 20:
            break
    scored = []
    for cx, cy, r in cands:
        sup, bgfit = _circle_scores(gray, bgdist, cx, cy, r)
        scored.append((sup * 0.6 + bgfit * 0.4, sup, bgfit, cx, cy, r))
    # prefer strong + large circles; reject circles inside an accepted disc
    scored = [s for s in scored if s[1] > 0.45 and s[2] > 0.5]
    scored.sort(key=lambda s: (round(s[0], 1), s[5]), reverse=True)
    accepted = []
    for sc, sup, bgfit, cx, cy, r in scored:
        if any(math.hypot(cx - ax, cy - ay) < (r + ar) * 0.85 for ax, ay, ar in accepted):
            continue
        accepted.append((cx, cy, r))
        if len(accepted) >= max_discs:
            break
    gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    discs = []
    for cx, cy, r in accepted:
        discs.append(tuple(float(v) for v in _refine_circle(gray_full, float(cx / scale), float(cy / scale),
                                                            float(r / scale))))
    if not discs:  # fall back: the whole image is the disc
        discs = [(W / 2, H / 2, min(W, H) / 2)]
    # reading order: rows then columns
    discs.sort(key=lambda d: (round(d[1] / (d[2] * 1.5)), d[0]))
    return discs


# --------------------------------------------------------------------------------------
# 2. Normalization
# --------------------------------------------------------------------------------------
_MASK = None


def disc_mask():
    global _MASK
    if _MASK is None:
        _MASK = np.zeros((NORM, NORM), np.uint8)
        cv2.circle(_MASK, (R, R), R - 1, 255, -1, cv2.LINE_AA)
    return _MASK


def warp_disc(img, cx, cy, r, angle_deg=0.0):
    """Crop disc to NORM x NORM, rotated by angle_deg (counter-clockwise, OpenCV convention)."""
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, R / r)
    M[0, 2] += R - cx
    M[1, 2] += R - cy
    out = cv2.warpAffine(img, M, (NORM, NORM), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    m = disc_mask()
    white = np.full_like(out, 255)
    a = (m.astype(np.float32) / 255)[..., None]
    return (out * a + white * (1 - a)).astype(np.uint8)


def rotate_norm(norm, angle_deg):
    M = cv2.getRotationMatrix2D((R, R), angle_deg, 1.0)
    return cv2.warpAffine(norm, M, (NORM, NORM), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


# --------------------------------------------------------------------------------------
# 3. Orientation
# --------------------------------------------------------------------------------------
def _box_geom(box):
    """long-edge angle (deg, image coords, mod 180), long length, short length."""
    e1 = box[1] - box[0]
    e2 = box[2] - box[1]
    l1, l2 = np.hypot(*e1), np.hypot(*e2)
    v, L, S = (e1, l1, l2) if l1 >= l2 else (e2, l2, l1)
    ang = math.degrees(math.atan2(v[1], v[0])) % 180.0
    return ang, L, S


def dominant_text_angle(boxes):
    """Weighted mode of text-line angles, mod 180. Returns (angle, peak_share, n_used)."""
    hist = np.zeros(180, np.float64)
    used = 0
    for b in boxes:
        b = b[0] if isinstance(b, tuple) else b
        c = b.mean(0)
        rr = math.hypot(c[0] - R, c[1] - R) / R
        if rr < HUB_BAND[1] * 0.9:      # hub text is curved/mirrored: ignore for orientation
            continue
        ang, L, S = _box_geom(b)
        if S < 6 or L / S < 1.8:        # need line-like boxes to know the direction
            continue
        w = L * min(L / S, 8)
        hist[int(round(ang)) % 180] += w
        used += 1
    if used == 0 or hist.sum() == 0:
        return 0.0, 0.0, 0
    k = np.exp(-0.5 * (np.arange(-10, 11) / 2.5) ** 2)
    padded = np.r_[hist[-10:], hist, hist[:10]]
    sm = np.convolve(padded, k, mode="same")[10:-10]
    peak = int(np.argmax(sm))
    # refine with circular weighted mean around the peak
    offs = (np.arange(180) - peak + 90) % 180 - 90
    sel = np.abs(offs) <= 5
    refined = peak + (offs[sel] * hist[sel]).sum() / max(hist[sel].sum(), 1e-9)
    share = hist[sel].sum() / hist.sum()
    return float(refined % 180), float(share), used


_WORD_RE = re.compile(r"[A-Za-z]{3,}")
_COMMON = set("""the and for of to in on with this not are all use copy disc edition server windows microsoft
part number english version rights reserved copyright corporation software license data service pack
for or by be is it at as from your you an no illegal lend standard professional enterprise developer
setup install cd dvd rom resale retail distribution system systems update updates media tools library""".split())


def read_score(lines):
    """How 'readable' an OCR result is: confidence-weighted chars, bonus for real-looking words."""
    s = 0.0
    for _, t, sc in lines:
        t = t.strip()
        if sc < 0.5 or len(t) < 2:
            continue
        words = _WORD_RE.findall(t)
        bonus = sum(1.0 if w.lower() in _COMMON else 0.3 for w in words)
        s += sc ** 2 * len(t) + 3 * bonus
    return s


def orient(norm):
    """Find rotation making the disc's text upright. Returns (angle_ccw_deg, info, upright_img, lines)."""
    det = ocr(norm, det_only=True)
    phi, share, used = dominant_text_angle(det)
    # Text baseline at phi (image coords, y down) -> rotating CCW by -phi... in OpenCV terms
    # getRotationMatrix2D(angle=phi) rotates the content so a baseline at +phi becomes horizontal.
    candidates = [phi, phi + 180]
    if used < 3 or share < 0.35:     # weak evidence: also try the perpendicular pair
        candidates += [phi + 90, phi + 270]
    results = []
    for a in candidates:
        img = rotate_norm(norm, a)
        lines = ocr(img)
        results.append((read_score(lines), a % 360, img, lines))
    results.sort(key=lambda x: -x[0])
    best = results[0]
    second = results[1][0] if len(results) > 1 else 0.0
    margin = (best[0] - second) / max(best[0], 1e-9)
    info = {"text_angle_mod180": round(phi, 2), "angle_peak_share": round(share, 3),
            "lines_used_for_angle": used, "read_score": round(best[0], 1),
            "runner_up_score": round(second, 1), "orientation_margin": round(margin, 3)}
    return best[1], info, best[2], best[3]


# --------------------------------------------------------------------------------------
# 4. Ring (curved) text by polar unwrapping
# --------------------------------------------------------------------------------------
def unwrap_ring(img, r0, r1, px_per_unit=1.0, overlap_deg=40):
    """Strip with the outer edge at the top; x runs clockwise starting at 3 o'clock.
    Returns (strip, theta_of_x, radius_of_y) so boxes can be mapped back to the disc."""
    rmid = (r0 + r1) / 2
    width = int(2 * math.pi * rmid * px_per_unit * (360 + overlap_deg) / 360)
    height = int((r1 - r0) * px_per_unit)
    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    theta = xs / (2 * math.pi * rmid * px_per_unit) * 2 * math.pi
    rad = r1 - ys / px_per_unit
    T, Rr = np.meshgrid(theta, rad)
    mx = (R + Rr * np.cos(T)).astype(np.float32)
    my = (R + Rr * np.sin(T)).astype(np.float32)
    strip = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return strip


def _chunks(strip, cw):
    h, w = strip.shape[:2]
    step = int(cw * 0.75)
    x = 0
    while x < w:
        yield x, strip[:, x:x + cw]
        if x + cw >= w:
            break
        x += step


def ring_text(img, band, px_per_unit, variants):
    """OCR a ring zone. variants: subset of {'cw','ccw','mirror_cw','mirror_ccw'}."""
    r0, r1 = band[0] * R, band[1] * R
    strip = unwrap_ring(img, r0, r1, px_per_unit)
    h = strip.shape[0]
    cw = max(900, h * 6)
    out = []
    for v in variants:
        s = strip
        if v == "ccw":
            s = cv2.rotate(strip, cv2.ROTATE_180)
        elif v == "mirror_cw":
            s = cv2.flip(strip, 1)
        elif v == "mirror_ccw":
            s = cv2.flip(strip, 0)
        for _, chunk in _chunks(s, cw):
            for box, t, sc in ocr(chunk):
                out.append({"text": t.strip(), "score": round(sc, 3), "variant": v})
    return out


# --------------------------------------------------------------------------------------
# 5. Barcodes
# --------------------------------------------------------------------------------------
def read_barcodes(img):
    try:
        from pyzbar import pyzbar
        from pyzbar.pyzbar import ZBarSymbol
    except Exception:  # zbar shared library missing
        return []
    syms = [ZBarSymbol.CODE39, ZBarSymbol.CODE93, ZBarSymbol.CODE128, ZBarSymbol.EAN13, ZBarSymbol.EAN8,
            ZBarSymbol.UPCA, ZBarSymbol.UPCE, ZBarSymbol.I25, ZBarSymbol.QRCODE, ZBarSymbol.DATAMATRIX
            if hasattr(ZBarSymbol, "DATAMATRIX") else ZBarSymbol.QRCODE]
    found = {}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for g in (gray, cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)):
        try:
            for b in pyzbar.decode(g, symbols=syms):
                val = b.data.decode("utf-8", "replace")
                found.setdefault(val, b.type)
        except Exception:
            pass
        if found:
            break
    return [{"data": k, "type": v} for k, v in found.items()]


# --------------------------------------------------------------------------------------
# 6. Field extraction
# --------------------------------------------------------------------------------------
MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December|"
          "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec")
RE_DATE = re.compile(rf"\b({MONTHS})\.?,?\s*((?:19|20)\d\d)\b", re.I)
RE_PART = re.compile(r"\b([A-Z]{1,3}\d{1,3}-\d{4,6}(?:-\d{1,3})?)\b")
RE_PART_LABELED = re.compile(r"Part\s*(?:Number|No\.?|#)\s*[:.]?\s*([A-Z0-9][A-Z0-9-]{4,})", re.I)
RE_COPY = re.compile(r"(?:©|\(c\)|copyright)\s*((?:19|20)\d\d(?:\s*[-–—]\s*(?:19|20)?\d\d)?)\s*,?\s*"
                     r"([A-Z][\w&.,' -]{2,60}?(?:Corporation|Corp\.?|Inc\.?|Ltd\.?|LLC|GmbH|Limited|Co\.))?", re.I)
RE_DISC = re.compile(r"\bDis[ck]\s*(?:No\.?\s*)?(\d+(?:\.\d+)?|[IVX]{1,4}|one|two|three|four)\b"
                     r"(?:\s*(?:of|/)\s*(\d+))?(?:\s*[-–—:]\s*(\w[\w ]{1,30}))?", re.I)
RE_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
RE_YEAR = re.compile(r"\b(19[89]\d|20[0-4]\d)\b")
LANGS = ["English", "Multilanguage", "Multi-language", "Multilingual", "French", "Français", "German", "Deutsch",
         "Spanish", "Español", "Italian", "Italiano", "Japanese", "Chinese", "Korean", "Portuguese", "Dutch",
         "Swedish", "Norwegian", "Danish", "Finnish", "Russian", "Polish", "Czech", "Hungarian", "Turkish"]
RE_LANG = re.compile(r"\b(" + "|".join(LANGS) + r")\b", re.I)
RE_LANGCODE = re.compile(r"^(EN|FR|DE|ES|IT|JA|JP|ZH|KO|PT|NL|SV|RU|PL|CS|ENU|ENG)$")
RE_BOILER = re.compile(r"license|licence|illegal|rights reserved|regardless|copy this|copies of|lend|resale|"
                       r"part n|©|http|www\.|subject to|distribution|corporation|eula|not for|acceptance|"
                       r"constitutes|agreement|authori[sz]ed|terms|installation|warranty|prohibited", re.I)


def extract_fields(label_lines, ring_lines, barcodes, hub_lines=()):
    texts = [l["text"] for l in label_lines] + [l["text"] for l in ring_lines]
    full = "\n".join(texts)
    hub_full = "\n".join(l["text"] for l in hub_lines)

    def uniq(seq):
        seen, out = set(), []
        for s in seq:
            k = s.lower()
            if k not in seen:
                seen.add(k)
                out.append(s)
        return out

    dates = uniq(f"{m.group(1).title()} {m.group(2)}" for m in RE_DATE.finditer(full))
    parts = uniq(RE_PART.findall(full) + [b["data"] for b in barcodes if RE_PART.fullmatch(b["data"])])
    labeled = uniq(m.group(1).rstrip(".-") for m in RE_PART_LABELED.finditer(full))
    copyrights = uniq(" ".join(x for x in m.groups() if x).strip() for m in RE_COPY.finditer(full))
    discs = []
    for m in RE_DISC.finditer(full):
        d = {"number": m.group(1)}
        if m.group(2):
            d["of"] = m.group(2)
        if m.group(3):
            d["label"] = m.group(3).strip()
        discs.append(d)
    langs = uniq([m.group(1).title() for m in RE_LANG.finditer(full)] +
                 [l["text"] for l in label_lines if RE_LANGCODE.match(l["text"].strip())])
    media = []
    if re.search(r"\bDVD\b", full, re.I):
        media.append("DVD")
    if re.search(r"\bCD[- ]?ROM\b|compact\s*disc|\bCD\b", full, re.I):
        media.append("CD")
    if re.search(r"blu[- ]?ray", full, re.I):
        media.append("Blu-ray")

    # Title guess: group label lines into text blocks (adjacent lines, similar font size), then
    # pick the block with the most content (chars x font height). Boilerplate is excluded.
    field_vals = {s.lower() for s in dates + parts + labeled}
    cand = []
    for l in label_lines:
        t = l["text"].strip(" •·*-")
        if l["score"] < 0.75 or len(t) < 2 or RE_BOILER.search(t):
            continue
        if t.lower() in field_vals or RE_DATE.fullmatch(t) or RE_DISC.match(t) or RE_LANG.fullmatch(t) \
                or RE_LANGCODE.match(t) or not re.search(r"[A-Za-z]{2}", t):
            continue
        cand.append(dict(l, text=t))
    blocks = []
    for c in sorted(cand, key=lambda c: (c["box"][1], c["box"][0])):
        for b in blocks:
            last = b[-1]
            gap = c["box"][1] - last["box"][3]
            overlap_x = min(c["box"][2], last["box"][2]) - max(c["box"][0], last["box"][0])
            if -0.5 * last["height"] < gap < 0.9 * max(c["height"], last["height"]) and overlap_x > -20 \
                    and 0.6 < c["height"] / max(last["height"], 1) < 1.6:
                b.append(c)
                break
        else:
            blocks.append([c])

    def block_score(b):
        chars = sum(len(re.sub(r"\W", "", x["text"])) for x in b)
        h = sum(x["height"] for x in b) / len(b)
        return min(chars, 80) ** 0.7 * h ** 1.3   # balance font size against amount of text

    # top three blocks: product name, brand/logo, big watermark... in some order
    ranked = sorted(blocks, key=block_score, reverse=True)[:3]
    title = [" / ".join(x["text"] for x in b[:8]) for b in ranked]
    big_text = [c["text"] for c in sorted(cand, key=lambda c: -c["height"])[:5]]

    return {
        "title_guess": " — ".join(title),
        "title_blocks": title,
        "largest_text": big_text,
        "dates": dates,
        "years": uniq(RE_YEAR.findall(full)),
        "part_numbers": parts,
        "part_numbers_labeled": labeled,
        "matrix_codes": [l["text"] for l in hub_lines if re.search(r"\d{3,}", l["text"])],
        "disc_numbers": discs,
        "languages": langs,
        "media_hints": media,
        "copyright": copyrights,
        "urls": uniq(RE_URL.findall(full)),
    }


# --------------------------------------------------------------------------------------
# Glue
# --------------------------------------------------------------------------------------
def _norm_txt(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())


def _is_cjk_noise(t):
    cjk = sum(1 for ch in t if "　" <= ch <= "鿿" or "가" <= ch <= "힯")
    return cjk > len(t) * 0.3


def _fuzzy_in(n, hay, thr=0.75):
    """Is n (approximately) a substring of hay?"""
    if not n or not hay:
        return False
    if n in hay:
        return True
    if len(n) > len(hay):
        return difflib.SequenceMatcher(None, n, hay).ratio() > thr
    L = len(n)
    return max(difflib.SequenceMatcher(None, n, hay[i:i + L]).ratio() for i in range(len(hay) - L + 1)) > thr


def dedupe_ring(ring, label_lines, min_score):
    # label text near the ring band gets re-read by the unwrap (sometimes mirrored): drop those
    label_norm = [_norm_txt(l["text"]) for l in label_lines]
    label_norm = label_norm + [x[::-1] for x in label_norm]
    keep = []
    for r in sorted(ring, key=lambda x: -x["score"] * len(x["text"])):
        n = _norm_txt(r["text"])
        if r["score"] < min_score or len(n) < 3 or _is_cjk_noise(r["text"]):
            continue
        if any(_fuzzy_in(n, ln) for ln in label_norm):
            continue
        dup = False
        for k in keep:
            kn = _norm_txt(k["text"])
            if n in kn or difflib.SequenceMatcher(None, n, kn).ratio() > 0.75:
                dup = True
                break
            if kn in n:   # longer version of something kept: replace it
                keep.remove(k)
                break
        if not dup:
            keep.append(r)
    return keep


def process_disc(img, circle, rings=True):
    cx, cy, r = circle
    norm = warp_disc(img, cx, cy, r)
    angle, info, upright, lines = orient(norm)

    label = []
    for box, t, sc in lines:
        c = box.mean(0)
        if math.hypot(c[0] - R, c[1] - R) / R < HUB_BAND[1] * 0.85 and sc < 0.9:
            continue  # junk from the hub ring; handled by ring pass
        if _is_cjk_noise(t) or not t.strip():
            continue
        ang, L, S = _box_geom(box)
        tilt = abs((ang + 90) % 180 - 90)
        if math.hypot(c[0] - R, c[1] - R) / R > RIM_BAND[0] and tilt > 8:
            continue  # curved rim text, read properly by the ring pass
        x0, y0 = box.min(0)
        x1, y1 = box.max(0)
        label.append({"text": t.strip(), "score": round(sc, 3),
                      "box": [int(x0), int(y0), int(x1), int(y1)], "height": round(float(S), 1)})
    label.sort(key=lambda l: (l["box"][1] // 12, l["box"][0]))

    rim, hub = [], []
    if rings:
        rim = dedupe_ring(ring_text(upright, RIM_BAND, 1.0, ["cw", "ccw"]), label, 0.85)
        hub = dedupe_ring(ring_text(upright, HUB_BAND, 2.0, ["cw", "ccw", "mirror_cw", "mirror_ccw"]),
                          label + rim, 0.80)

    codes = read_barcodes(upright)
    fields = extract_fields(label, rim, codes, hub)
    # Total rotation applied to the original scan (CCW degrees) to make the disc upright.
    return upright, {
        "center_px": [round(cx, 1), round(cy, 1)],
        "radius_px": round(r, 1),
        "rotation_ccw_deg": round(angle % 360, 2),
        "orientation": info,
        "needs_review": bool(info["orientation_margin"] < 0.25 or info["read_score"] < 40),
        "fields": fields,
        "barcodes": codes,
        "label_lines": label,
        "rim_text": rim,
        "hub_text": hub,
    }


def _dpi(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            d = im.info.get("dpi")
            return float(d[0]) if d else None
    except Exception:
        return None


def process_file(path: str, out_dir: str, rings: bool, img_fmt: str, use_dpi: bool):
    t0 = time.time()
    p = Path(path)
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        return {"source_file": str(p), "error": "could not read image"}
    dpi = _dpi(p) if use_dpi else None
    circles = find_discs(img, dpi)
    results = []
    for i, c in enumerate(circles):
        disc_id = f"{p.stem}" + (f"_d{i + 1}" if len(circles) > 1 else "")
        try:
            upright, rec = process_disc(img, c, rings)
        except Exception as e:
            results.append({"disc_id": disc_id, "source_file": str(p), "error": repr(e),
                            "trace": traceback.format_exc()})
            continue
        img_path = Path(out_dir) / "images" / f"{disc_id}.{img_fmt}"
        cv2.imwrite(str(img_path), upright, [cv2.IMWRITE_JPEG_QUALITY, 92] if img_fmt == "jpg" else [])
        rec = {"disc_id": disc_id, "source_file": str(p), "disc_index": i + 1, "discs_in_scan": len(circles),
               "image": str(img_path), **rec}
        with open(Path(out_dir) / "json" / f"{disc_id}.json", "w") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)
        results.append(rec)
    return {"source_file": str(p), "discs": results, "seconds": round(time.time() - t0, 2)}


# --------------------------------------------------------------------------------------
# Outputs: CSV + SQLite
# --------------------------------------------------------------------------------------
CSV_COLS = ["disc_id", "source_file", "disc_index", "discs_in_scan", "rotation_ccw_deg", "needs_review",
            "title_guess", "dates", "part_numbers", "part_numbers_labeled", "matrix_codes", "disc_numbers", "languages",
            "media_hints", "copyright", "barcodes", "rim_text", "hub_text", "all_label_text", "image"]


def csv_row(rec):
    f = rec["fields"]
    j = lambda xs: " | ".join(xs)
    return {
        "disc_id": rec["disc_id"], "source_file": rec["source_file"], "disc_index": rec["disc_index"],
        "discs_in_scan": rec["discs_in_scan"], "rotation_ccw_deg": rec["rotation_ccw_deg"],
        "needs_review": rec["needs_review"], "title_guess": f["title_guess"], "dates": j(f["dates"]),
        "part_numbers": j(f["part_numbers"]), "part_numbers_labeled": j(f["part_numbers_labeled"]),
        "matrix_codes": j(f.get("matrix_codes", [])),
        "disc_numbers": j(" ".join(filter(None, [d["number"], d.get("of") and "of " + d["of"], d.get("label")]))
                          for d in f["disc_numbers"]),
        "languages": j(f["languages"]), "media_hints": j(f["media_hints"]), "copyright": j(f["copyright"]),
        "barcodes": j(b["data"] for b in rec["barcodes"]),
        "rim_text": j(x["text"] for x in rec["rim_text"]), "hub_text": j(x["text"] for x in rec["hub_text"]),
        "all_label_text": j(l["text"] for l in rec["label_lines"]), "image": rec["image"],
    }


def open_db(path):
    db = sqlite3.connect(path)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS discs(
        disc_id TEXT PRIMARY KEY, source_file TEXT, disc_index INT, discs_in_scan INT,
        rotation_ccw_deg REAL, needs_review INT, title_guess TEXT, dates TEXT, part_numbers TEXT,
        part_numbers_labeled TEXT, matrix_codes TEXT, disc_numbers TEXT, languages TEXT, media_hints TEXT, copyright TEXT,
        barcodes TEXT, image TEXT, record_json TEXT);
    CREATE TABLE IF NOT EXISTS text_lines(
        disc_id TEXT, zone TEXT, text TEXT, score REAL, x0 INT, y0 INT, x1 INT, y1 INT, height REAL);
    CREATE INDEX IF NOT EXISTS ix_lines_disc ON text_lines(disc_id);
    CREATE TABLE IF NOT EXISTS errors(source_file TEXT, disc_id TEXT, error TEXT);
    """)
    try:
        db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS text_fts USING fts5(disc_id UNINDEXED, zone UNINDEXED, text)")
    except sqlite3.OperationalError:
        pass  # sqlite built without FTS5
    return db


def db_insert(db, rec):
    row = csv_row(rec)
    db.execute("DELETE FROM text_lines WHERE disc_id=?", (rec["disc_id"],))
    try:
        db.execute("DELETE FROM text_fts WHERE disc_id=?", (rec["disc_id"],))
        has_fts = True
    except sqlite3.OperationalError:
        has_fts = False
    db.execute("INSERT OR REPLACE INTO discs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        row["disc_id"], row["source_file"], row["disc_index"], row["discs_in_scan"], row["rotation_ccw_deg"],
        int(row["needs_review"]), row["title_guess"], row["dates"], row["part_numbers"],
        row["part_numbers_labeled"], row["matrix_codes"], row["disc_numbers"], row["languages"], row["media_hints"],
        row["copyright"], row["barcodes"], row["image"], json.dumps(rec, ensure_ascii=False)))
    lines = [("label", l) for l in rec["label_lines"]] + [("rim", l) for l in rec["rim_text"]] + \
            [("hub", l) for l in rec["hub_text"]]
    for zone, l in lines:
        b = l.get("box", [None] * 4)
        db.execute("INSERT INTO text_lines VALUES(?,?,?,?,?,?,?,?,?)",
                   (rec["disc_id"], zone, l["text"], l["score"], *b, l.get("height")))
        if has_fts:
            db.execute("INSERT INTO text_fts VALUES(?,?,?)", (rec["disc_id"], zone, l["text"]))


# --------------------------------------------------------------------------------------
def _init_worker(threads):
    logging.basicConfig(level=logging.WARNING)
    get_engine(threads)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Detect, orient and OCR CD/DVD scans.")
    ap.add_argument("inputs", nargs="+", help="image files and/or folders (searched recursively)")
    ap.add_argument("-o", "--out", default="disc_ocr_output", help="output folder")
    ap.add_argument("-j", "--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="parallel worker processes")
    ap.add_argument("--no-rings", action="store_true", help="skip rim/hub ring text (about 2x faster)")
    ap.add_argument("--no-dpi", action="store_true", help="ignore image DPI metadata when sizing discs")
    ap.add_argument("--image-format", choices=["jpg", "png"], default="jpg")
    ap.add_argument("--force", action="store_true", help="re-process scans that already have output")
    a = ap.parse_args(argv)

    files = []
    for inp in a.inputs:
        p = Path(inp)
        if p.is_dir():
            outr = Path(a.out).resolve()
            for f in sorted(p.rglob("*")):
                rel = f.relative_to(p).parts
                if f.suffix.lower() not in IMG_EXTS or outr in f.resolve().parents:
                    continue
                # skip hidden folders, virtualenvs and package dirs (they contain test images)
                if any(x.startswith(".") or x in ("site-packages", "node_modules", "__pycache__") for x in rel[:-1]):
                    continue
                files.append(f)
        elif p.suffix.lower() in IMG_EXTS:
            files.append(p)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "json").mkdir(parents=True, exist_ok=True)
    db = open_db(str(out / "discs.sqlite"))

    done = set()
    if not a.force:
        done = {r[0] for r in db.execute("SELECT DISTINCT source_file FROM discs")}
    files = [f.resolve() for f in files]
    todo = [str(f) for f in files if str(f) not in done]
    print(f"{len(files)} images found, {len(files) - len(todo)} already done, processing {len(todo)} "
          f"with {a.workers} workers", file=sys.stderr)

    threads = max(1, (os.cpu_count() or 2) // max(a.workers, 1))
    t0 = time.time()
    n = 0
    with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(threads,)) as ex:
        futs = {ex.submit(process_file, f, str(out), not a.no_rings, a.image_format, not a.no_dpi): f for f in todo}
        for fut in as_completed(futs):
            n += 1
            f = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {"source_file": f, "error": repr(e)}
            if "error" in res:
                db.execute("INSERT INTO errors VALUES(?,?,?)", (f, None, res["error"]))
                print(f"[{n}/{len(todo)}] {f}: ERROR {res['error']}", file=sys.stderr)
            for rec in res.get("discs", []):
                if "error" in rec:
                    db.execute("INSERT INTO errors VALUES(?,?,?)", (f, rec["disc_id"], rec["error"]))
                    print(f"[{n}/{len(todo)}] {rec['disc_id']}: ERROR {rec['error']}", file=sys.stderr)
                    continue
                db_insert(db, rec)
                flag = "  [REVIEW]" if rec["needs_review"] else ""
                print(f"[{n}/{len(todo)}] {rec['disc_id']}: rot {rec['rotation_ccw_deg']:6.1f}°  "
                      f"{rec['fields']['title_guess'][:70]}{flag}", file=sys.stderr)
            db.commit()
    # CSV is regenerated from the DB so it always covers every processed disc
    with open(out / "discs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, CSV_COLS)
        w.writeheader()
        for (rj,) in db.execute("SELECT record_json FROM discs ORDER BY disc_id"):
            w.writerow(csv_row(json.loads(rj)))
    db.close()
    dt = time.time() - t0
    print(f"done: {n} images in {dt:.1f}s ({dt / max(n, 1):.2f}s/image). Output in {out}/", file=sys.stderr)


if __name__ == "__main__":
    main()
