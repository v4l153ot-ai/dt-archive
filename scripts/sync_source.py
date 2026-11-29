#!/usr/bin/env python3
"""
Visual Atlas — sync the index with the source folder.

Compares the folder on disk to checkpoints/index_state.json and:
  • drops images that were deleted from the folder (and their local derivatives)
  • re-processes images whose size or mtime changed
  • processes new images (CLIP model loaded only if there is work to do)
Originals are only ever READ — never modified, moved or deleted.

The previous state is backed up to checkpoints/index_state.backup-<timestamp>.json.
Run via:  ./scripts/atlas.sh refresh   (sync + layouts + atlas + tags + db)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from pipeline.scan import IMAGE_EXTENSIONS  # noqa: E402

from pipeline import config as C  # noqa: E402

SOURCE_DIR = C.SOURCE_DIR
STATE = C.STATE_FILE
DERIV = C.DERIVATIVES


def fingerprint(path: str) -> tuple[int, str]:
    return os.path.getsize(path), datetime.fromtimestamp(os.path.getmtime(path)).isoformat()


def main() -> None:
    t0 = time.time()
    state = json.loads(STATE.read_text())
    indexed = {it["source_path"]: it for it in state["processed"]}

    on_disk: dict[str, tuple[int, str]] = {}
    for root, _, files in os.walk(SOURCE_DIR):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS:
                p = os.path.join(root, f)
                on_disk[p] = fingerprint(p)

    deleted = [p for p in indexed if p not in on_disk]
    changed = [p for p in on_disk if p in indexed and
               (indexed[p].get("file_size_bytes"), indexed[p].get("modified_time")) != on_disk[p]]
    new = [p for p in on_disk if p not in indexed]
    print(f"Folder: {len(on_disk)} images | indexed: {len(indexed)}")
    print(f"  deleted: {len(deleted)}  changed: {len(changed)}  new: {len(new)}")

    if not (deleted or changed or new):
        print("Index already matches the folder.")
        return

    backup = STATE.with_name(f"index_state.backup-{datetime.now():%Y%m%d_%H%M%S}.json")
    shutil.copy2(STATE, backup)
    print(f"  backup: {backup.name}")

    drop = set(deleted) | set(changed)
    kept = [it for it in state["processed"] if it["source_path"] not in drop]
    removed_ids = {indexed[p].get("id") for p in drop if indexed[p].get("id")}

    todo = changed + new
    added: list[dict] = []
    if todo:
        from scripts.index_full import process_single_image
        from pipeline.embeddings import ClipEmbedder
        emb = ClipEmbedder()
        for i, p in enumerate(todo, 1):
            try:
                added.append(process_single_image(p, SOURCE_DIR, emb, str(DERIV)))
            except Exception as e:  # keep going; log it
                added.append({"source_path": p, "error": str(e)})
            if i % 50 == 0 or i == len(todo):
                print(f"  processed {i}/{len(todo)}")

    state["processed"] = kept + added
    state["failed"] = [f for f in state.get("failed", []) if f.get("path") in on_disk] + \
                      [{"path": a["source_path"], "error": a["error"]} for a in added if a.get("error")]
    state["total_files"] = len(on_disk)
    state["status"] = "completed"
    state["completed_at"] = datetime.now().isoformat()
    state["last_sync"] = {"at": state["completed_at"], "deleted": len(deleted),
                          "changed": len(changed), "new": len(new)}

    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, STATE)

    # Remove derivatives for IDs no longer referenced (duplicates share an ID)
    live_ids = {it.get("id") for it in state["processed"] if it.get("id")}
    purged = 0
    for img_id in removed_ids - live_ids:
        for name in (f"{img_id}_thumb.jpg", f"{img_id}_preview.jpg", f"{img_id}.avif"):
            f = DERIV / img_id[:2] / name
            if f.exists():
                f.unlink()
                purged += 1

    print(f"Index now: {len(state['processed'])} files, {len(live_ids)} unique images; "
          f"purged {purged} derivative files; {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
