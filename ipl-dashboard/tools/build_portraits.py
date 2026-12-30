"""Build clean head-and-shoulders portrait crops from player card images.

Dev-time helper (requires Pillow + numpy, which are not needed at dashboard
runtime). Run from ``ipl-dashboard/``:
    ..\\.venv\\Scripts\\python.exe tools\\build_portraits.py

The generated JPEGs live in ``assets/portraits/`` mirroring
``assets/players/``. Every portrait has the same 0.70 width/height aspect
ratio and excludes the card's name strip. Runtime code never touches the
original cards for Overview portraits; if a portrait file is missing it
falls back to the original card or an initials badge.

Two source layouts exist:

* Regular player cards: the portrait sits at the top of the card and the
  name strip is in the bottom ~28%. We crop the top 72% around the subject.
* Tall CSK lineup cards: each screenshot includes a sliver of the adjacent
  card and a yellow banner from the row above. Those are detected and
  trimmed (grey card border, yellow band, bottom name strip).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "assets" / "players"
DST = ROOT / "assets" / "portraits"

CROP_HEIGHT_FRACTION = 0.72  # drops the bottom name strip on regular cards
OUT_ASPECT = 0.70  # width / height of every generated portrait
OUT_WIDTH = 240


def _subject_center(img: Image.Image, crop_h: int) -> float:
    """Find the main subject's horizontal centre, ignoring side slivers."""
    w = img.width
    px = img.load()
    # Column-wise count of "non background" pixels in the top crop.
    scores = [0.0] * w
    for x in range(3, w - 3):
        hits = 0
        for y in range(0, crop_h, 2):
            r, g, b = px[x, y]
            if min(r, g, b) < 225 or (max(r, g, b) - min(r, g, b)) > 28:
                hits += 1
        scores[x] = hits / max(1, crop_h // 2)
    # Group columns into runs separated by near-empty gaps.
    runs: list[tuple[int, int, float]] = []
    start = None
    total = 0.0
    for x in range(w):
        if scores[x] >= 0.05:
            if start is None:
                start, total = x, 0.0
            total += scores[x]
        elif start is not None:
            runs.append((start, x - 1, total))
            start = None
    if start is not None:
        runs.append((start, w - 1, total))
    if not runs:
        return w / 2
    # Main subject = the run carrying the most visual weight.
    best = max(runs, key=lambda run: run[2])
    return (best[0] + best[1]) / 2


def _tall_card_box(arr: np.ndarray) -> tuple[int, int, int, int, float]:
    """Interior crop bounds (left, top, right, bottom) + head centre."""
    h, w, _ = arr.shape
    lo = arr.min(axis=2)
    hi = arr.max(axis=2)
    grey = (lo > 120) & (hi < 240) & ((hi - lo) < 25)
    col_frac = grey[40:105, :].mean(axis=0)
    border_cols = [x for x in range(4, min(48, w)) if col_frac[x] > 0.5]
    left = min(w - 1, (max(border_cols) + 4) if border_cols else 26)

    dark = lo[14:90, 40:130] < 120
    frac = dark.mean(axis=1)
    hair = next((14 + i for i, f in enumerate(frac) if f > 0.02), 28)
    top = max(14, hair - 5)
    # The name strip starts at y=213 on every tall card.
    bottom = min(212, h - 44)

    band = arr[top : min(bottom, top + 45), left:]
    dark_cols = (band.min(axis=2) < 120).mean(axis=0)
    idx = [i for i, v in enumerate(dark_cols) if v > 0.04]
    center = (left + (idx[0] + idx[-1]) / 2) if idx else (left + w) / 2
    return left, top, w - 2, bottom, center


def crop_portrait(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img).astype(int)
    if img.height > img.width:
        left, top, right, bottom, center = _tall_card_box(arr)
        crop_h = bottom - top
        crop_w = min(int(round(crop_h * OUT_ASPECT)), right - left)
        crop_h = min(crop_h, int(round(crop_w / OUT_ASPECT)))
        bottom = top + crop_h
    else:
        crop_h = min(img.height, max(40, int(round(img.height * CROP_HEIGHT_FRACTION))))
        crop_w = max(24, int(round(crop_h * OUT_ASPECT)))
        left, right = 0, img.width
        top, bottom = 0, crop_h
        center = _subject_center(img, crop_h)

    x0 = int(round(center - crop_w / 2))
    x0 = max(left, min(x0, right - crop_w))
    portrait = img.crop((x0, top, x0 + crop_w, bottom))
    out_h = max(1, int(round(OUT_WIDTH * portrait.height / portrait.width)))
    return portrait.resize((OUT_WIDTH, out_h), Image.Resampling.LANCZOS)


def main() -> None:
    count = 0
    for src in sorted(SRC.rglob("*.png")):
        rel = src.relative_to(SRC).with_suffix(".jpg")
        dst = DST / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        crop_portrait(src).save(dst, "JPEG", quality=88, optimize=True)
        count += 1
    print(f"Wrote {count} portraits to {DST}")


if __name__ == "__main__":
    main()
