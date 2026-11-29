"""
Visual Atlas — Database loader.
Loads indexed data from checkpoint JSON into PostgreSQL/Supabase.
Handles: images, embeddings, map_layouts tables.
Only loads items that have embeddings + derivatives.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import config as C  # noqa: E402

PROJECT_DIR = C.PROJECT
STATE_FILE = C.STATE_FILE
LAYOUTS_DIR = C.LAYOUTS

# Database connection (local PostgreSQL)
DB_URL = C.DB_URL


def load_state() -> dict:
    if not STATE_FILE.exists():
        raise FileNotFoundError(f"No checkpoint at {STATE_FILE}. Run index_full.py first.")
    with open(STATE_FILE) as f:
        return json.load(f)


def load_to_postgres(dry_run: bool = False):
    """Load indexed data into PostgreSQL."""
    import psycopg2
    from psycopg2.extras import execute_batch

    state = load_state()
    processed = state.get("processed", [])
    model_config = state.get("model_config", {})

    # Filter to items with embeddings
    valid = [item for item in processed if item.get("embedding") and item.get("id")]
    print(f"Loading {len(valid)} items into database (dry_run={dry_run})")

    if dry_run:
        print(f"Would insert {len(valid)} images, {len(valid)} embeddings")
        print(f"Model: {model_config.get('model_name', '?')} dim={model_config.get('embedding_dim', '?')}")
        return

    conn = psycopg2.connect(DB_URL)
    conn.autocommit = False
    cur = conn.cursor()

    # ─── Insert images ────────────────────────────────────────
    print("Inserting images...")
    t0 = time.time()

    hidden = C.private_ids(state)
    image_rows = []
    embedding_rows = []

    for item in valid:
        img_id = item["id"]
        # Build image row — only public fields, no source_path
        image_rows.append((
            img_id,
            item.get("source_hash", ""),
            item.get("relative_path", ""),  # private — admin only
            item.get("filename", ""),
            item.get("format", item.get("extension", "").lstrip(".").upper()),
            item.get("width", 0),
            item.get("height", 0),
            item.get("file_size_bytes", 0),
            item.get("thumb_path", ""),
            item.get("preview_path", ""),
            item.get("avif_path", ""),
            json.dumps(item.get("exif_metadata", {})),  # private
            json.dumps(item.get("sd_settings", {})),
            item.get("source_prompt", ""),
            item.get("suggested_caption", ""),
            json.dumps(item.get("suggested_tags", [])),
            json.dumps(item.get("confirmed_tags", [])),
            item.get("manual_caption", ""),
            item.get("manual_title", ""),
            item.get("attribution", ""),
            img_id not in hidden,  # is_published (private folders stay hidden)
            None,  # published_at
            item.get("created_time"),
            item.get("modified_time"),
            item.get("created_time"),  # indexed_at
        ))

    # Upsert in batches
    batch_size = 500
    for i in range(0, len(image_rows), batch_size):
        batch = image_rows[i:i + batch_size]
        execute_batch(cur, """
            INSERT INTO images (
                id, source_hash, relative_path, filename, format, width, height,
                file_size_bytes, thumb_path, preview_path, avif_path,
                exif_metadata, extracted_metadata, source_prompt,
                suggested_caption, suggested_tags, confirmed_tags,
                manual_caption, manual_title, attribution,
                is_published, published_at, created_at, updated_at, indexed_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                thumb_path = EXCLUDED.thumb_path,
                preview_path = EXCLUDED.preview_path,
                avif_path = EXCLUDED.avif_path,
                indexed_at = EXCLUDED.indexed_at,
                updated_at = now()
        """, batch)
        conn.commit()
        print(f"  Images: {min(i + batch_size, len(image_rows))}/{len(image_rows)}")

    img_time = time.time() - t0
    print(f"  Images inserted in {img_time:.1f}s")

    # ─── Prune images no longer in the index (deleted from source folder) ──
    # embeddings / map_layouts / collection_images cascade on delete.
    live_ids = list({item["id"] for item in valid})
    cur.execute("SELECT count(*) FROM images WHERE NOT (id = ANY(%s));", (live_ids,))
    stale = cur.fetchone()[0]
    if stale:
        cur.execute("DELETE FROM images WHERE NOT (id = ANY(%s));", (live_ids,))
        conn.commit()
    print(f"  Pruned {stale} images no longer in the source folder")

    # ─── Insert embeddings ────────────────────────────────────
    print("Inserting embeddings...")
    t0 = time.time()

    model_version = f"{model_config.get('model_name', 'ViT-L-14')}-{model_config.get('pretrained', 'openai')}"

    for i in range(0, len(valid), batch_size):
        batch = valid[i:i + batch_size]
        emb_rows = []
        for item in batch:
            if item.get("embedding"):
                # Convert list to pgvector format
                emb_str = "[" + ",".join(str(x) for x in item["embedding"]) + "]"
                emb_rows.append((item["id"], emb_str, model_version))

        execute_batch(cur, """
            INSERT INTO embeddings (image_id, embedding, model_version)
            VALUES (%s, %s::vector, %s)
            ON CONFLICT (image_id) DO UPDATE SET
                embedding = EXCLUDED.embedding,
                model_version = EXCLUDED.model_version
        """, emb_rows)
        conn.commit()
        print(f"  Embeddings: {min(i + batch_size, len(valid))}/{len(valid)}")

    emb_time = time.time() - t0
    print(f"  Embeddings inserted in {emb_time:.1f}s")

    # ─── Insert map layouts ───────────────────────────────────
    for layout_file in LAYOUTS_DIR.glob("layout_*.json"):
        if layout_file.name.endswith(".json"):
            print(f"Loading layout: {layout_file.name}")
            with open(layout_file) as f:
                layout = json.load(f)

            layout_type = layout.get("layout_type", "umap")
            version = layout.get("version", "umap-v1")
            image_ids = layout.get("image_ids", [])
            coords = layout.get("coords", [])

            layout_rows = []
            for j, img_id in enumerate(image_ids):
                if j < len(coords):
                    layout_rows.append((img_id, version, layout_type, float(coords[j][0]), float(coords[j][1])))

            for i in range(0, len(layout_rows), batch_size):
                batch = layout_rows[i:i + batch_size]
                execute_batch(cur, """
                    INSERT INTO map_layouts (image_id, layout_version, layout_type, x, y)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (image_id, layout_version) DO UPDATE SET
                        x = EXCLUDED.x,
                        y = EXCLUDED.y
                """, batch)
                conn.commit()
            print(f"  {len(layout_rows)} layout points inserted ({version})")

    # ─── Insert indexing state ────────────────────────────────
    state_row = (
        state.get("run_id", ""),
        state.get("status", "completed"),
        state.get("total_files", 0),
        len(processed),
        len(state.get("failed", [])),
        json.dumps(state.get("failed", [])[:100]),
        state.get("started_at"),
        state.get("completed_at"),
        f"Model: {model_version}, Embeddings: {len(valid)}",
    )
    cur.execute("""
        INSERT INTO indexing_state (run_id, status, total_images, processed_images, failed_images, error_log, started_at, completed_at, notes)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, state_row)
    conn.commit()

    # ─── Rebuild ivfflat index with proper lists ──────────────
    print("Rebuilding vector index...")
    n_rows = len(valid)
    n_lists = max(1, min(n_rows // 100, 1000))
    cur.execute(f"DROP INDEX IF EXISTS idx_embeddings_embedding;")
    cur.execute("SET maintenance_work_mem = '512MB';")
    cur.execute(f"CREATE INDEX idx_embeddings_embedding ON embeddings USING ivfflat (embedding vector_cosine_ops) WITH (lists = {n_lists});")
    conn.commit()
    print(f"  ivfflat index with {n_lists} lists")

    # ─── Stats ────────────────────────────────────────────────
    cur.execute("SELECT count(*) FROM images;")
    img_count = cur.fetchone()[0]
    cur.execute("SELECT count(*) FROM embeddings;")
    emb_count = cur.fetchone()[0]
    cur.execute("SELECT count(*) FROM images WHERE is_published = true;")
    pub_count = cur.fetchone()[0]
    cur.execute("SELECT count(*) FROM map_layouts;")
    layout_count = cur.fetchone()[0]

    print(f"\n{'='*50}")
    print(f"DATABASE LOADED")
    print(f"{'='*50}")
    print(f"  Images: {img_count}")
    print(f"  Embeddings: {emb_count}")
    print(f"  Published: {pub_count}")
    print(f"  Layout points: {layout_count}")
    print(f"  Model: {model_version}")

    cur.close()
    conn.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    load_to_postgres(dry_run=args.dry_run)
