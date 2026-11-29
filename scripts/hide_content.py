#!/usr/bin/env python3
"""
Hide nude / sexualised images from the public site (reversible; originals never touched).

Rule (from scripts/score_nsfw.py + score_nsfw_vit.py):
    dedicated NSFW detector ≥ 0.15   OR   CLIP "nude/sexy" score ≥ 0.70
Effects:
  • checkpoints/hidden_ids.json — permanent list, respected by load_db / build_atlas / refresh
  • DB: is_published = false  → gone from search, similar, tags, timeline, layouts
  • public derivatives moved to derivatives_hidden/ (not web-served)
Then rebuild sprite sheets (build_atlas.py) and restart the API.

  ATLAS_DATASET=mood .venv/bin/python scripts/hide_content.py            # apply
  ATLAS_DATASET=mood .venv/bin/python scripts/hide_content.py --undo     # restore all
  ATLAS_DATASET=mood .venv/bin/python scripts/hide_content.py --keep ID  # un-hide one image
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import config as C  # noqa: E402

VIT_TH, CLIP_TH = 0.15, 0.70
HIDDEN = C.CHECKPOINTS / "hidden_ids.json"
KEEP = C.CHECKPOINTS / "hidden_keep.json"     # manual "this one is fine" overrides
QUAR = C.ROOT / "derivatives_hidden"


def move(iid: str, to_hidden: bool):
    src_root, dst_root = (C.DERIVATIVES, QUAR) if to_hidden else (QUAR, C.DERIVATIVES)
    for f in (src_root / iid[:2]).glob(f"{iid}_*"):
        (dst_root / iid[:2]).mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), dst_root / iid[:2] / f.name)


def set_published(ids, value: bool):
    import psycopg2
    conn = psycopg2.connect(C.DB_URL)
    cur = conn.cursor()
    cur.execute("UPDATE images SET is_published = %s, updated_at = now() WHERE id = ANY(%s)", (value, list(ids)))
    n = cur.rowcount
    conn.commit(); conn.close()
    return n


def main():
    args = sys.argv[1:]
    current = set(json.loads(HIDDEN.read_text())) if HIDDEN.exists() else set()
    keep = set(json.loads(KEEP.read_text())) if KEEP.exists() else set()

    if args[:1] == ["--undo"]:
        for i in current: move(i, False)
        print("restored", set_published(current, True)); HIDDEN.unlink(missing_ok=True); return
    if args[:1] == ["--keep"]:
        ids = set(args[1:]); keep |= ids; KEEP.write_text(json.dumps(sorted(keep)))
        for i in ids & current: move(i, False)
        set_published(ids & current, True)
        HIDDEN.write_text(json.dumps(sorted(current - ids))); print("un-hid", len(ids & current)); return

    clip = json.loads((C.CHECKPOINTS / "nsfw_scores.json").read_text())
    vit = json.loads((C.CHECKPOINTS / "nsfw_vit.json").read_text())
    flagged = {i for i, s in vit.items() if s >= VIT_TH} | {i for i, s in clip.items() if s >= CLIP_TH}
    man = C.CHECKPOINTS / "hidden_manual.json"          # reviewed by eye, beyond the automatic rule
    if man.exists():
        flagged |= set(json.loads(man.read_text()))
    flagged -= keep
    new = flagged - current
    for i in new: move(i, True)
    HIDDEN.write_text(json.dumps(sorted(current | flagged)))
    n = set_published(current | flagged, False)
    print(f"[{C.NAME}] flagged {len(flagged):,} (new {len(new):,}); DB rows unpublished {n:,}; total hidden {len(current | flagged):,}")


if __name__ == "__main__":
    main()
