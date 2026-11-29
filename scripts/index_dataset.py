#!/usr/bin/env python3
"""
Visual Atlas — fast, resumable dataset indexer (used for large folders like Mood).

  ATLAS_DATASET=mood .venv/bin/python scripts/index_dataset.py

• Images only: jpg/jpeg/png/webp/gif/bmp/tiff/avif/heic (PDFs, video, docs ignored).
• Skips tiny files/icons (< min_side px on the longest side).
• Parallel decode + derivatives (process pool), batched CLIP embedding on MPS.
• Append-only progress (checkpoints/progress.jsonl): safe to stop and resume anytime.
• Exact duplicates (same SHA-256) are embedded once and share an ID.
• Originals are only read — never modified, moved or deleted.
At the end, writes checkpoints/index_state.json in the same format as index_full.py,
so layouts / tags / db / atlas scripts work unchanged.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import config as C  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".heif"}
PROGRESS = C.CHECKPOINTS / "progress.jsonl"
EMB_DIR = C.CHECKPOINTS / "emb"
MIN_SIDE = int(C.CFG.get("min_side", 0))
MIN_BYTES = 2048
BATCH = 64
WORKERS = max(2, (os.cpu_count() or 8) - 2)


def discover() -> list[str]:
    out = []
    for root, dirs, files in os.walk(C.SOURCE_DIR):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in files:
            if f.startswith(".") or os.path.splitext(f)[1].lower() not in EXTS:
                continue
            p = os.path.join(root, f)
            try:
                if os.path.getsize(p) >= MIN_BYTES:
                    out.append(p)
            except OSError:
                pass
    out.sort()
    return out


def work(path: str) -> dict:
    """Runs in a worker process: hash, decode, derivatives, 224px CLIP input."""
    from PIL import Image, ImageFile, ImageOps
    ImageFile.LOAD_TRUNCATED_IMAGES = True   # many web-saved JPEGs are missing a few trailing bytes
    try:
        import pillow_avif  # noqa: F401
    except Exception:
        pass
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except Exception:
        pass
    from pipeline.derivatives import generate_derivatives

    st = os.stat(path)
    rec = {
        "source_path": path,
        "relative_path": os.path.relpath(path, C.SOURCE_DIR),
        "filename": os.path.basename(path),
        "extension": os.path.splitext(path)[1].lower(),
        "file_size_bytes": st.st_size,
        "created_time": datetime.fromtimestamp(getattr(st, "st_birthtime", st.st_ctime)).isoformat(),
        "modified_time": datetime.fromtimestamp(st.st_mtime).isoformat(),
    }
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        rec["source_hash"] = h.hexdigest()
        rec["id"] = rec["source_hash"][:16]
        with Image.open(path) as im:
            rec["format"] = im.format
            im.seek(0)
            im = ImageOps.exif_transpose(im)
            rec["width"], rec["height"] = im.size
            if max(im.size) < MIN_SIDE:
                rec["skip"] = f"small ({im.size[0]}x{im.size[1]})"
                return rec
            rgb = im.convert("RGB")
        d = generate_derivatives(path, str(C.DERIVATIVES), rec["id"], generate_avif=False)
        rec["thumb_path"], rec["preview_path"], rec["avif_path"] = d.get("thumb", ""), d.get("preview", ""), ""
        # CLIP input: shortest side 224, centre crop — matches open_clip preprocessing
        w, h2 = rgb.size
        s = 224 / min(w, h2)
        small = rgb.resize((max(224, round(w * s)), max(224, round(h2 * s))), Image.Resampling.BICUBIC)
        L, T = (small.width - 224) // 2, (small.height - 224) // 2
        buf = io.BytesIO()
        small.crop((L, T, L + 224, T + 224)).save(buf, "PNG")
        rec["_clip"] = buf.getvalue()
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    return rec


def main() -> None:
    t0 = time.time()
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    files = discover()
    done: dict[str, dict] = {}
    if PROGRESS.exists():
        for line in PROGRESS.read_text().splitlines():
            try:
                r = json.loads(line)
                done[r["source_path"]] = r
            except Exception:
                pass
    # re-do files whose size/mtime changed
    todo = []
    for p in files:
        r = done.get(p)
        if r and not r.get("error"):          # failed files are retried on every run
            try:
                st = os.stat(p)
                if r.get("file_size_bytes") == st.st_size and r.get("modified_time") == datetime.fromtimestamp(st.st_mtime).isoformat():
                    continue
            except OSError:
                continue
        todo.append(p)
    print(f"[{C.NAME}] {len(files):,} image files in {C.SOURCE_DIR} | done {len(files) - len(todo):,} | todo {len(todo):,} | workers {WORKERS}")

    embedded_ids = {f.stem for f in EMB_DIR.glob("*.npy")} if todo else set()
    if todo:
        import numpy as np
        import torch
        from PIL import Image
        from pipeline.embeddings import ClipEmbedder
        emb = ClipEmbedder()
        pre = emb.preprocess
        pf = open(PROGRESS, "a")
        pending: list[tuple[dict, bytes]] = []
        n_ok = n_skip = n_err = 0
        last = time.time()

        def flush():
            nonlocal pending
            if not pending:
                return
            ims = []
            for rec, png in pending:
                ims.append(pre(Image.open(io.BytesIO(png)).convert("RGB")))
            x = torch.stack(ims).to(emb.device)
            with torch.no_grad(), torch.autocast(emb.device, enabled=emb.device in ("mps", "cuda")):
                v = emb.model.encode_image(x)
            v = (v / v.norm(dim=-1, keepdim=True)).float().cpu().numpy().astype("float32")
            for (rec, _), vec in zip(pending, v):
                np.save(EMB_DIR / f"{rec['id']}.npy", vec)
                embedded_ids.add(rec["id"])
                pf.write(json.dumps(rec) + "\n")
            pf.flush()
            pending = []

        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            for i, rec in enumerate(ex.map(work, todo, chunksize=8), 1):
                png = rec.pop("_clip", None)
                if rec.get("error") or rec.get("skip"):
                    n_err += bool(rec.get("error")); n_skip += bool(rec.get("skip"))
                    pf.write(json.dumps(rec) + "\n")
                elif rec["id"] in embedded_ids:      # exact duplicate of an embedded image
                    pf.write(json.dumps(rec) + "\n"); n_ok += 1
                else:
                    pending.append((rec, png)); n_ok += 1
                    if len(pending) >= BATCH:
                        flush()
                if time.time() - last > 15 or i == len(todo):
                    last = time.time()
                    el = time.time() - t0
                    rate = i / el
                    print(f"  {i:,}/{len(todo):,}  {rate:.1f} img/s  ETA {(len(todo) - i) / rate / 60:.1f} min  "
                          f"(ok {n_ok:,} skipped {n_skip:,} errors {n_err:,})", flush=True)
            flush()
        pf.close()
        print(f"Indexed in {(time.time() - t0) / 60:.1f} min")

    # ─── assemble index_state.json (current files only) ──────────
    import numpy as np
    recs: dict[str, dict] = {}
    for line in PROGRESS.read_text().splitlines():
        try:
            r = json.loads(line)
            recs[r["source_path"]] = r
        except Exception:
            pass
    alive = set(files)
    processed, failed, skipped = [], [], 0
    for p, r in recs.items():
        if p not in alive:
            continue
        if r.get("skip"):
            skipped += 1
            continue
        if r.get("error"):
            failed.append({"path": p, "error": r["error"]})
            continue
        f = EMB_DIR / f"{r['id']}.npy"
        if not f.exists():
            failed.append({"path": p, "error": "missing embedding"})
            continue
        r = dict(r)
        r["embedding"] = np.load(f).round(6).tolist()
        processed.append(r)
    state = {
        "run_id": datetime.now().strftime("%Y%m%d_%H%M%S"), "source_dir": C.SOURCE_DIR,
        "status": "completed", "total_files": len(files), "processed": processed, "failed": failed,
        "started_at": datetime.fromtimestamp(t0).isoformat(), "completed_at": datetime.now().isoformat(),
        "model_config": {"model_name": "ViT-L-14", "pretrained": "openai", "embedding_dim": 768},
        "skipped_small": skipped,
    }
    tmp = C.STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, C.STATE_FILE)
    uniq = len({r["id"] for r in processed})
    print(f"[{C.NAME}] index: {len(processed):,} files, {uniq:,} unique images, "
          f"{skipped:,} skipped (small), {len(failed):,} failed")


if __name__ == "__main__":
    main()
