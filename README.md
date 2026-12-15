<p align="center">
  <img src="docs/logo.jpg" alt="disc_ocr logo" width="320">
</p>

# disc_ocr

Finds CDs/DVDs in flatbed scans, rotates each one upright, and pulls out its text as structured data.
Everything runs locally (OpenCV, RapidOCR/PP-OCR models on ONNX Runtime, zbar). Works on macOS, Windows and Linux.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# barcodes need the zbar library:  macOS: brew install zbar   Debian/Ubuntu: apt install libzbar0
# (Windows: the pyzbar wheel includes zbar)
```
The first run downloads nothing extra. The OCR models ship inside the `rapidocr` package.

## Run

```bash
.venv/bin/python disc_ocr.py /path/to/scans -o /path/to/output -j 6
```
* Takes files and/or folders (recursive; hidden folders and virtualenvs are skipped).
* **Resumable**: re-running skips scans already in the database, so you can add scans over time. `--force` redoes everything.
* `--no-rings` skips the curved rim/hub text, about 2x faster.
* `-j` sets the number of worker processes. On a 10-core Mac this runs at about 0.75 s per scan with rings.
* DPI metadata (if present) is used to know how big a disc should be. `--no-dpi` turns that off.

## Output

| path | what |
|---|---|
| `images/<scan>.jpg` | each disc cropped, centered, rotated upright, background masked white (1200x1200) |
| `json/<scan>.json` | everything for one disc (see below) |
| `discs.csv` | one row per disc, for a spreadsheet |
| `discs.sqlite` | `discs` table (same columns as CSV + full JSON), `text_lines` (every text line with zone/box/confidence), `text_fts` full-text index, `errors` |

A scan with several discs produces `<scan>_d1`, `<scan>_d2`, ... in reading order.

Per-disc JSON:
* `rotation_ccw_deg`: degrees counter-clockwise the original had to be rotated to be upright
* `needs_review`: low-confidence orientation or almost no readable text
* `fields`: `title_guess`, `title_blocks`, `dates`, `years`, `part_numbers`, `part_numbers_labeled`,
  `matrix_codes` (from the hub ring), `disc_numbers`, `languages`, `media_hints` (CD/DVD), `copyright`, `urls`
* `barcodes`, `label_lines` (text + confidence + box + font height), `rim_text`, `hub_text`

Search example:
```sql
SELECT d.disc_id, d.title_guess FROM text_fts f JOIN discs d USING(disc_id) WHERE text_fts MATCH 'biztalk';
```

## How it works

1. **Find discs**: Hough circles on a downscaled image. Each candidate is scored by edge support around the circle
   and by whether the area just outside looks like background. The best non-overlapping circles are kept, then refined
   with a least-squares fit to the rim edge.
2. **Normalize**: warp each disc to a fixed 1200 px square.
3. **Orientation (any angle)**: the OCR text detector finds text-line boxes. A weighted histogram of their angles
   (mod 180°) gives the skew to about ±0.5°. The disc is rotated both ways (θ and θ+180°) and fully OCR'd. The way that reads
   with more confidence and more real words wins. If the text evidence is weak, θ+90° and θ+270° are tried too.
4. **Ring text**: the rim band (70–99% of the radius) and hub band (15–40%) are polar-unwrapped into straight strips
   and OCR'd clockwise and counter-clockwise. The hub is also read mirrored, because moulded matrix codes are read through the plastic.
   Anything that duplicates label text is dropped.
5. **Barcodes**: zbar on the upright image.
6. **Fields**: regexes and layout heuristics. The title is the text block with the best mix of font size and amount of text.

## Tested on
48 real scans plus synthetic tests: every scan randomly rotated through 0–360° (and again clustered around 45°/135°/...),
and A4 pages with 3–4 rotated discs each. Orientation was right on all of them, with errors under 0.6°.
