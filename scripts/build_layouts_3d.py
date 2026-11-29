#!/usr/bin/env python3
"""Visual Atlas — build 3D UMAP + 3D t-SNE layouts from the current index."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.build_layouts import load_embeddings_from_state, save_layout  # noqa: E402


def main() -> None:
    ids, embs = load_embeddings_from_state()
    print(f"Loaded {len(ids)} embeddings")

    from sklearn.manifold import TSNE
    t0 = time.time()
    c = TSNE(n_components=3, perplexity=min(30, len(embs) - 1), random_state=42,
             metric="cosine", init="pca", learning_rate="auto").fit_transform(embs)
    save_layout(ids, c, "tsne", "tsne-3d-v1", {"time_s": round(time.time() - t0, 1), "dim": 3})

    import umap
    t0 = time.time()
    c = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=42,
                  metric="cosine").fit_transform(embs)
    save_layout(ids, c, "umap", "umap-3d-v1", {"time_s": round(time.time() - t0, 1), "dim": 3})


if __name__ == "__main__":
    main()
