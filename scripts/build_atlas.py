#!/usr/bin/env python3
"""
Visual Atlas — texture atlas builder.

Packs every thumbnail into 2048x2048 sprite sheets (64px cells, aspect ratio
preserved) so the frontend can render the whole collection as images in a
handful of WebGL draw calls. Writes derivatives/atlas/atlas_NN.jpg + manifest.json.

Manifest items: id -> [sheet_index, x, y, w, h]  (pixel rect of the image inside the sheet)
Re-run after indexing new images: ./scripts/atlas.sh atlas
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import config as C  # noqa: E402

DERIV = C.DERIVATIVES
OUT = DERIV / "atlas"
LAYOUT = C.LAYOUTS / "layout_umap-v1.json"

CELL = 64
PAD = 1
SHEET = 2048


def main() -> None:
    t0 = time.time()
    layout = json.loads(LAYOUT.read_text())
    hidden = C.private_ids(json.loads(C.STATE_FILE.read_text())) if C.STATE_FILE.exists() else C.hidden_ids()
    ids: list[str] = []
    seen: set[str] = set(hidden)
    for i in layout["image_ids"]:  # layout order keeps neighbours on the same sheet
        if i not in seen:
            seen.add(i)
            ids.append(i)

    per_row = SHEET // CELL
    per_sheet = per_row * per_row
    OUT.mkdir(parents=True, exist_ok=True)

    items: dict[str, list[int]] = {}
    sheets: list[str] = []
    sheet: Image.Image | None = None
    sheet_idx = -1
    slot = 0
    missing = 0

    def flush() -> None:
        if sheet is not None:
            name = f"atlas_{sheet_idx:02d}.jpg"
            sheet.save(OUT / name, "JPEG", quality=82, optimize=True)
            sheets.append(name)

    for id_ in ids:
        p = DERIV / id_[:2] / f"{id_}_thumb.jpg"
        if not p.exists():
            missing += 1
            continue
        if slot % per_sheet == 0:
            flush()
            sheet_idx += 1
            sheet = Image.new("RGB", (SHEET, SHEET), (10, 10, 10))
        local = slot % per_sheet
        cx = (local % per_row) * CELL
        cy = (local // per_row) * CELL
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((CELL - 2 * PAD, CELL - 2 * PAD), Image.Resampling.LANCZOS)
                w, h = im.size
                x = cx + (CELL - w) // 2
                y = cy + (CELL - h) // 2
                sheet.paste(im, (x, y))
        except Exception as e:  # corrupt thumb — skip it
            print(f"  skip {id_}: {e}")
            missing += 1
            continue
        items[id_] = [sheet_idx, x, y, w, h]
        slot += 1
    flush()

    manifest = {"version": 1, "cell": CELL, "sheet_size": SHEET, "sheets": sheets, "items": items}
    (OUT / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
    size_mb = sum((OUT / s).stat().st_size for s in sheets) / 1e6
    print(f"Atlas: {len(items)} images in {len(sheets)} sheets ({size_mb:.1f} MB), "
          f"{missing} missing thumbs, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
