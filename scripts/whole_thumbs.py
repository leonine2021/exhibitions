"""Whole-work thumbnails for the index, for works the story shows only as a region.

Writes public/works/NN-whole-thumb.webp (640px). Sources: the scan in SCANS when there is
one, else the exhibition PDF (../NN_*.pdf, needs pymupdf).

Run: python scripts/whole_thumbs.py [NN ...]
"""
import sys

import numpy as np
from PIL import Image

import prepare_images as P

REGION_ONLY = ["00", "03", "06", "08", "10", "13"]
# extra turn (degrees counter-clockwise) so the whole work stands the way the artist's own
# crop of it does (matched by template against crops/NN.jpg)
TURN = {"06": 180, "10": 180}  # 08 stays upright as scanned, by choice


def printed(img):
    """The printed area plus a margin of paper, paper tone neutralized (as in prepare_images.export)."""
    a = np.asarray(img)
    h, w, _ = a.shape
    y0, y1, x0, x1 = P.ink_bbox(a)
    m = int(max(y1 - y0, x1 - x0) * 0.045)
    y0, y1 = max(0, y0 - m), min(h, y1 + m)
    x0, x1 = max(0, x0 - m), min(w, x1 + m)
    crop = a[y0:y1, x0:x1].astype(np.float32)
    ring = np.concatenate([crop[: m // 2].reshape(-1, 3), crop[-m // 2 :].reshape(-1, 3)])
    bright = ring[ring.mean(axis=1) >= np.percentile(ring.mean(axis=1), 40)]
    gain = P.PAPER / np.median(bright, axis=0)
    return Image.fromarray(np.clip(crop * gain, 0, 255).astype(np.uint8))


def source(key):
    img = P.load_scan(key) if key in P.SCANS else P.load_pdf(key)
    deg = TURN.get(key)
    return img.rotate(deg, expand=True) if deg else img


def main(keys):
    for key in keys:
        out = printed(source(key))
        out.thumbnail((P.THUMB, P.THUMB), Image.LANCZOS)
        out.save(P.OUT / f"{key}-whole-thumb.webp", quality=80, method=6)
        print(key, out.size)


if __name__ == "__main__":
    main(sys.argv[1:] or REGION_ONLY)
