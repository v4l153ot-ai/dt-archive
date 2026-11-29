"""
Visual Atlas — Update suggested tags in PostgreSQL.
Loads suggested_tags.json into the images table.
"""
import json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import config as C  # noqa: E402

TAGS_FILE = C.CHECKPOINTS / "suggested_tags.json"
DB_URL = C.DB_URL

def update_tags():
    import psycopg2
    from psycopg2.extras import execute_batch

    with open(TAGS_FILE) as f:
        tags_data = json.load(f)

    print(f"Updating {len(tags_data)} images with suggested tags...")

    conn = psycopg2.connect(DB_URL)
    cur = conn.cursor()

    rows = []
    for img_id, data in tags_data.items():
        rows.append((
            json.dumps(data.get("suggested_tags", [])),
            data.get("suggested_caption", ""),
            img_id
        ))

    batch_size = 500
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        execute_batch(cur, """
            UPDATE images SET
                suggested_tags = %s,
                suggested_caption = %s,
                updated_at = now()
            WHERE id = %s
        """, batch)
        conn.commit()
        if (i + batch_size) % 2000 < batch_size:
            print(f"  Updated {min(i + batch_size, len(rows))}/{len(rows)}")

    # Verify
    cur.execute("SELECT count(*) FROM images WHERE suggested_tags != '[]'::jsonb;")
    count = cur.fetchone()[0]
    cur.execute("SELECT count(*) FROM images WHERE suggested_caption IS NOT NULL AND suggested_caption != '';")
    caption_count = cur.fetchone()[0]

    cur.close()
    conn.close()

    print(f"\nDone. {count} images have tags, {caption_count} have captions.")

if __name__ == "__main__":
    update_tags()
