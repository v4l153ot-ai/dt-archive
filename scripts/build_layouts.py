"""
Visual Atlas — UMAP/t-SNE layout builder.
Precomputes 2D map coordinates from full-dimensional embeddings.
Versions layouts to avoid rearranging during browsing.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import config as C  # noqa: E402

PROJECT_DIR = str(C.PROJECT)
LAYOUTS_DIR = str(C.LAYOUTS)
CHECKPOINT_DIR = str(C.CHECKPOINTS)
STATE_FILE = str(C.STATE_FILE)


def load_embeddings_from_state() -> tuple[list[str], np.ndarray]:
    """Load embeddings from index_state.json checkpoint."""
    with open(STATE_FILE) as f:
        state = json.load(f)
    
    ids = []
    embeddings = []
    
    for item in state["processed"]:
        if "embedding" in item and item["embedding"]:
            ids.append(item["id"])
            embeddings.append(item["embedding"])
    
    return ids, np.array(embeddings, dtype=np.float32)


def build_umap_layout(
    embeddings: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 42,
) -> tuple[np.ndarray, dict]:
    """Build UMAP 2D layout from embeddings."""
    import umap
    t0 = time.time()
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(n_neighbors, len(embeddings) - 1),
        min_dist=min_dist,
        random_state=random_state,
        metric="cosine",
    )
    coords = reducer.fit_transform(embeddings)
    elapsed = time.time() - t0
    return coords, {
        "time_s": round(elapsed, 2),
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
        "metric": "cosine",
    }


def build_tsne_layout(
    embeddings: np.ndarray,
    perplexity: int = 30,
    random_state: int = 42,
) -> tuple[np.ndarray, dict]:
    """Build t-SNE 2D layout from embeddings."""
    from sklearn.manifold import TSNE
    t0 = time.time()
    tsne = TSNE(
        n_components=2,
        perplexity=min(perplexity, len(embeddings) - 1),
        random_state=random_state,
        metric="cosine",
        init="pca",
        learning_rate="auto",
    )
    coords = tsne.fit_transform(embeddings)
    elapsed = time.time() - t0
    return coords, {
        "time_s": round(elapsed, 2),
        "perplexity": perplexity,
        "metric": "cosine",
    }


def save_layout(
    image_ids: list[str],
    coords: np.ndarray,
    layout_type: str,
    version: str,
    metadata: dict,
    output_dir: str = LAYOUTS_DIR,
) -> str:
    """Save layout to JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    
    layout_data = {
        "layout_type": layout_type,
        "version": version,
        "metadata": metadata,
        "image_ids": image_ids,
        "coords": coords.tolist(),
        "created_at": __import__("datetime").datetime.now().isoformat(),
    }
    
    filepath = os.path.join(output_dir, f"layout_{version}.json")
    with open(filepath, "w") as f:
        json.dump(layout_data, f)
    
    print(f"Layout saved: {filepath}")
    return filepath


def build_all_layouts():
    """Build both UMAP and t-SNE layouts from current embeddings."""
    print("Loading embeddings from checkpoint...")
    ids, embeddings = load_embeddings_from_state()
    print(f"  Loaded {len(ids)} embeddings, dim={embeddings.shape[1]}")
    
    # UMAP
    print("\nBuilding UMAP layout...")
    umap_coords, umap_meta = build_umap_layout(embeddings)
    save_layout(ids, umap_coords, "umap", "umap-v1", umap_meta)
    
    # t-SNE
    print("\nBuilding t-SNE layout...")
    tsne_coords, tsne_meta = build_tsne_layout(embeddings)
    save_layout(ids, tsne_coords, "tsne", "tsne-v1", tsne_meta)
    
    print("\nAll layouts built.")


if __name__ == "__main__":
    build_all_layouts()
