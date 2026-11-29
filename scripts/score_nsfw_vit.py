#!/usr/bin/env python3
"""
Second-opinion NSFW classifier (Falconsai/nsfw_image_detection, ViT, runs locally on MPS).
Scores every candidate image (CLIP score ≥ CAND) from its 800px preview.
Writes checkpoints/nsfw_vit.json  {id: p_nsfw}.

  ATLAS_DATASET=mood .venv/bin/python scripts/score_nsfw_vit.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import config as C  # noqa: E402

CAND = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15
MODEL = "Falconsai/nsfw_image_detection"


def main():
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    clip = json.loads((C.CHECKPOINTS / "nsfw_scores.json").read_text())
    ids = [i for i, s in clip.items() if s >= CAND]
    out_p = C.CHECKPOINTS / "nsfw_vit.json"
    done = json.loads(out_p.read_text()) if out_p.exists() else {}
    todo = [i for i in ids if i not in done]
    print(f"[{C.NAME}] candidates {len(ids):,} (clip ≥ {CAND}) | todo {len(todo):,}")

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModelForImageClassification.from_pretrained(MODEL).to(dev).eval()
    nsfw_idx = [k for k, v in model.config.id2label.items() if v.lower() == "nsfw"][0]

    t0 = time.time()
    B = 32
    for b in range(0, len(todo), B):
        batch, ims = todo[b:b + B], []
        keep = []
        for iid in batch:
            d = C.DERIVATIVES / iid[:2]
            p = d / f"{iid}_preview.jpg"
            if not p.exists():
                p = d / f"{iid}_thumb.jpg"
            try:
                ims.append(Image.open(p).convert("RGB")); keep.append(iid)
            except Exception:
                done[iid] = -1
        if ims:
            x = proc(images=ims, return_tensors="pt").to(dev)
            with torch.no_grad():
                pr = model(**x).logits.softmax(-1)[:, nsfw_idx].float().cpu().tolist()
            for iid, s in zip(keep, pr):
                done[iid] = round(s, 4)
        if (b // B) % 20 == 0:
            out_p.write_text(json.dumps(done))
            print(f"  {b + len(batch):,}/{len(todo):,}  {time.time() - t0:.0f}s", flush=True)
    out_p.write_text(json.dumps(done))
    v = [s for i, s in done.items() if s >= 0]
    for th in (0.5, 0.7, 0.9):
        print(f"  vit ≥ {th}: {sum(s >= th for s in v):,}")


if __name__ == "__main__":
    main()
