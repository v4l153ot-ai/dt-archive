#!/usr/bin/env python3
"""
Score every image in a dataset for nudity / sexualised content (CLIP zero-shot on the
stored ViT-L-14 embeddings — no new model download). Writes checkpoints/nsfw_scores.json:
  {id: score}  where score = probability mass on the "nude / sexy" prompts.

  ATLAS_DATASET=mood .venv/bin/python scripts/score_nsfw.py
Then review + apply with scripts/hide_content.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import config as C  # noqa: E402

POS = [
    "a photo of a naked woman", "a photo of a naked man", "a nude person", "full frontal nudity",
    "a topless woman", "bare breasts", "a woman in lingerie", "a woman in underwear posing",
    "a sexy woman posing seductively", "a woman in a bikini posing", "an erotic photo",
    "a pornographic image", "a sexy pin-up girl", "a shirtless man posing seductively",
    "a man in underwear posing", "a nude painting", "a nude sculpture", "a nude drawing",
    "a woman's bare buttocks", "a sensual boudoir photo", "a playboy magazine photo",
]
NEG = [
    "a photo of a building", "an interior design photo", "a room", "a landscape", "a city street",
    "a diagram", "a floor plan", "a graphic design layout", "a poster with text", "a screenshot",
    "an abstract pattern", "a product photo", "furniture", "a car", "a spaceship", "a map",
    "a portrait of a fully clothed person", "a person wearing clothes", "a fashion model in a coat",
    "a group of clothed people", "a man in a suit", "a woman in a dress", "a painting of a landscape",
    "a sculpture", "a book cover", "a logo", "food", "an animal", "a plant", "a sci-fi illustration",
    "a black and white photo of people", "an old engraving", "a magazine page",
]


def main():
    import psycopg2
    from pipeline.embeddings import ClipEmbedder
    conn = psycopg2.connect(C.DB_URL)
    cur = conn.cursor()
    cur.execute("SELECT image_id, embedding::text FROM embeddings ORDER BY image_id")
    rows = cur.fetchall()
    conn.close()
    ids = [r[0] for r in rows]
    X = np.stack([np.fromstring(r[1].strip("[]"), sep=",", dtype=np.float32) for r in rows])
    print(f"[{C.NAME}] {len(ids):,} embeddings")

    emb = ClipEmbedder()
    T = np.stack([np.asarray(emb.embed_text(t)[0], dtype=np.float32) for t in POS + NEG])
    logits = 100.0 * X @ T.T
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(1, keepdims=True)
    score = p[:, : len(POS)].sum(1)
    out = {i: round(float(s), 4) for i, s in zip(ids, score)}
    (C.CHECKPOINTS / "nsfw_scores.json").write_text(json.dumps(out))
    for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        print(f"  score ≥ {th:.1f}: {(score >= th).sum():,}")


if __name__ == "__main__":
    main()
