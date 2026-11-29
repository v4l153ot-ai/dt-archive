#!/usr/bin/env python3
"""
Visual Atlas — Sync script.
Uploads published image derivatives to Cloudflare R2,
syncs metadata to Supabase, and invalidates caches.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECT_DIR = Path(__file__).resolve().parent.parent
STATE_FILE = PROJECT_DIR / "checkpoints" / "index_state.json"
DERIVATIVES_DIR = PROJECT_DIR / "derivatives"


def load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    raise FileNotFoundError(f"No index state at {STATE_FILE}. Run index_full.py first.")


def get_published_items(state: dict) -> list[dict]:
    """Get all items that should be published (in dev: all processed items)."""
    return [item for item in state.get("processed", []) if item.get("id")]


def list_derivative_files(image_id: str) -> dict:
    """Return relative paths for an image's derivatives."""
    prefix = image_id[:2]
    files = {}
    for suffix, name in [
        ("thumb", f"{image_id}_thumb.jpg"),
        ("preview", f"{image_id}_preview.jpg"),
        ("avif", f"{image_id}.avif"),
    ]:
        path = DERIVATIVES_DIR / prefix / name
        if path.exists():
            files[suffix] = str(path)
    return files


def dry_run():
    """Print what would be synced without uploading."""
    state = load_state()
    items = get_published_items(state)
    print(f"=== Dry Run: {len(items)} items to sync ===\n")

    total_size = 0
    for item in items[:10]:
        img_id = item["id"]
        files = list_derivative_files(img_id)
        print(f"  {img_id}: {list(files.keys())}")
        for fpath in files.values():
            total_size += os.path.getsize(fpath)

    if len(items) > 10:
        print(f"  ... and {len(items) - 10} more")

    all_size = sum(
        os.path.getsize(f)
        for item in items
        for f in list_derivative_files(item["id"]).values()
    )
    print(f"\n  Total derivative size: {all_size / 1e6:.1f} MB")
    print(f"  Items: {len(items)}")


def upload_to_r2():
    """Upload derivatives to Cloudflare R2 using wrangler."""
    state = load_state()
    items = get_published_items(state)
    print(f"Uploading {len(items)} items' derivatives to R2...")

    # This uses wrangler r2 object put commands
    # In production, use the S3-compatible API with boto3
    import subprocess

    uploaded = 0
    errors = 0

    for item in items:
        img_id = item["id"]
        files = list_derivative_files(img_id)

        for derivative_type, local_path in files.items():
            prefix = img_id[:2]
            if derivative_type == "thumb":
                key = f"{prefix}/{img_id}_thumb.jpg"
            elif derivative_type == "preview":
                key = f"{prefix}/{img_id}_preview.jpg"
            elif derivative_type == "avif":
                key = f"{prefix}/{img_id}.avif"
            else:
                continue

            try:
                result = subprocess.run(
                    [
                        "npx", "wrangler", "r2", "object", "put",
                        f"visual-atlas/{key}",
                        f"--file={local_path}",
                        "--remote",
                    ],
                    capture_output=True, text=True, timeout=30
                )
                if result.returncode == 0:
                    uploaded += 1
                else:
                    errors += 1
                    print(f"  Error uploading {key}: {result.stderr[:200]}")
            except Exception as e:
                errors += 1
                print(f"  Exception uploading {key}: {e}")

        if (uploaded // 3) % 100 == 0 and uploaded > 0:
            print(f"  Uploaded {uploaded // 3}/{len(items)} items")

    print(f"\nDone. Uploaded: {uploaded}, Errors: {errors}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        dry_run()
    else:
        upload_to_r2()
