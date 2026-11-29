"""
Visual Atlas — Full indexing pipeline.
Resumable, incremental, with checkpoints and error logging.
Never modifies, moves, or deletes original images.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.scan import scan_directory, compute_file_hash, get_image_dimensions, find_accompanying_txt, extract_exif, ImageRecord, IMAGE_EXTENSIONS, UNSUPPORTED
from pipeline.derivatives import generate_derivatives, get_derivative_sizes
from pipeline.embeddings import ClipEmbedder

import hashlib

# ─── Configuration ──────────────────────────────────────────────
SOURCE_DIR = os.path.expanduser("~/Documents/DYLAN AI ART")
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DERIVATIVES_DIR = os.path.join(PROJECT_DIR, "derivatives")
LOGS_DIR = os.path.join(PROJECT_DIR, "logs")
CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "checkpoints")
STATE_FILE = os.path.join(CHECKPOINT_DIR, "index_state.json")
BATCH_SIZE = 32


def ensure_dirs():
    for d in [DERIVATIVES_DIR, LOGS_DIR, CHECKPOINT_DIR]:
        os.makedirs(d, exist_ok=True)


def load_state() -> dict:
    """Load checkpoint state for resumability."""
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {
        "run_id": None,
        "source_dir": SOURCE_DIR,
        "status": "pending",
        "total_files": 0,
        "processed": [],
        "failed": [],
        "started_at": None,
        "completed_at": None,
        "model_config": None,
    }


def save_state(state: dict):
    """Save checkpoint state."""
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def scan_all_files(source_dir: str) -> list[str]:
    """Walk directory and return all image file paths."""
    all_files = []
    for root, dirs, files in os.walk(source_dir):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                all_files.append(os.path.join(root, f))
    return all_files


def process_single_image(
    image_path: str,
    source_root: str,
    embedder: ClipEmbedder,
    derivatives_dir: str,
) -> dict:
    """Process a single image: hash, derivatives, embedding, metadata."""
    result = {
        "source_path": image_path,
        "relative_path": os.path.relpath(image_path, source_root),
        "filename": os.path.basename(image_path),
        "extension": os.path.splitext(image_path)[1].lower(),
        "file_size_bytes": os.path.getsize(image_path),
        "created_time": datetime.fromtimestamp(os.path.getctime(image_path)).isoformat(),
        "modified_time": datetime.fromtimestamp(os.path.getmtime(image_path)).isoformat(),
        "error": None,
    }
    
    # Hash
    try:
        source_hash = compute_file_hash(image_path)
        result["source_hash"] = source_hash
        result["id"] = source_hash[:16]
    except Exception as e:
        result["error"] = f"hash_error: {e}"
        return result
    
    # Dimensions
    try:
        w, h = get_image_dimensions(image_path)
        result["width"] = w
        result["height"] = h
    except Exception as e:
        result["width"] = 0
        result["height"] = 0
        result["error"] = f"dimension_error: {e}"
    
    # Derivatives
    try:
        d_paths = generate_derivatives(
            image_path,
            derivatives_dir,
            result["id"],
            generate_avif=True,
        )
        d_sizes = get_derivative_sizes(d_paths)
        result["thumb_path"] = d_paths.get("thumb", "")
        result["preview_path"] = d_paths.get("preview", "")
        result["avif_path"] = d_paths.get("avif", "")
        result["thumb_size"] = d_sizes.get("thumb", 0)
        result["preview_size"] = d_sizes.get("preview", 0)
        result["avif_size"] = d_sizes.get("avif", 0)
    except Exception as e:
        result["error"] = f"derivative_error: {e}"
        # Continue — we still want embedding even if derivatives fail
    
    # Embedding
    try:
        emb, emb_time = embedder.embed_image(image_path)
        result["embedding"] = emb
        result["embedding_time_ms"] = round(emb_time * 1000, 1)
    except Exception as e:
        result["embedding_error"] = str(e)
        if not result["error"]:
            result["error"] = f"embedding_error: {e}"
    
    # EXIF (private) — skip for PNG (no EXIF), only read for JPEG/TIFF
    try:
        if result["extension"] in (".jpg", ".jpeg", ".tiff", ".tif"):
            result["exif_metadata"] = extract_exif(image_path)
        else:
            result["exif_metadata"] = {}
    except Exception:
        result["exif_metadata"] = {}
    
    # Accompanying txt (SD settings)
    txt_path = find_accompanying_txt(image_path)
    result["accompanying_txt"] = txt_path
    if txt_path and os.path.exists(txt_path):
        try:
            with open(txt_path) as f:
                txt_content = f.read()
            # Try to parse as JSON (SD settings)
            try:
                settings = json.loads(txt_content)
                result["sd_settings"] = settings
                result["source_prompt"] = settings.get("prompt", "")
                if not result["source_prompt"]:
                    prompts = settings.get("prompts", {})
                    if prompts:
                        result["source_prompt"] = prompts.get("0", "")
            except json.JSONDecodeError:
                result["source_prompt"] = ""
        except Exception:
            pass
    
    return result


def run_full_index(resume: bool = True):
    """Run the full indexing pipeline."""
    ensure_dirs()
    
    state = load_state()
    
    if resume and state.get("status") == "running":
        print(f"Resuming from checkpoint: {len(state['processed'])} already processed")
    else:
        state = {
            "run_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "source_dir": SOURCE_DIR,
            "status": "running",
            "total_files": 0,
            "processed": [],
            "failed": [],
            "started_at": datetime.now().isoformat(),
            "completed_at": None,
            "model_config": None,
        }
        save_state(state)
    
    # Scan all files
    print("[1/3] Scanning source directory...")
    all_files = scan_all_files(SOURCE_DIR)
    total = len(all_files)
    state["total_files"] = total
    print(f"  Found {total} image files")
    
    # Filter already-processed
    already_done = set(item["source_path"] for item in state["processed"])
    to_process = [f for f in all_files if f not in already_done]
    print(f"  Already processed: {len(already_done)}, remaining: {len(to_process)}")
    
    # Load CLIP model
    print("[2/3] Loading CLIP model...")
    embedder = ClipEmbedder()
    state["model_config"] = embedder.get_config()
    save_state(state)
    
    # Process each file
    print(f"[3/3] Processing {len(to_process)} images...")
    t_start = time.time()
    
    checkpoint_interval = 50  # Save every 50 images
    error_log = []
    
    for i, image_path in enumerate(to_process):
        try:
            result = process_single_image(
                image_path,
                SOURCE_DIR,
                embedder,
                DERIVATIVES_DIR,
            )
            state["processed"].append(result)
            if result.get("error"):
                state["failed"].append({
                    "path": image_path,
                    "error": result["error"],
                })
        except Exception as e:
            state["failed"].append({"path": image_path, "error": str(e)})
            error_log.append({"path": image_path, "error": str(e), "timestamp": datetime.now().isoformat()})
        
        # Progress
        total_done = len(state["processed"])
        if total_done % 100 == 0 or total_done == len(to_process) + len(already_done):
            elapsed = time.time() - t_start
            rate = (total_done - len(already_done)) / elapsed if elapsed > 0 else 0
            eta = (len(to_process) - (total_done - len(already_done))) / rate if rate > 0 else 0
            print(f"  [{total_done}/{total}] {rate:.1f} img/s, ETA: {eta/60:.1f}min")
        
        # Checkpoint
        if total_done % checkpoint_interval == 0:
            save_state(state)
    
    # Final save
    state["status"] = "completed"
    state["completed_at"] = datetime.now().isoformat()
    save_state(state)
    
    # Write error log
    if error_log:
        error_path = os.path.join(LOGS_DIR, f"errors_{state['run_id']}.json")
        with open(error_path, "w") as f:
            json.dump(error_log, f, indent=2)
        print(f"  Errors logged: {error_path} ({len(error_log)} errors)")
    
    # Summary
    total_time = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"INDEXING COMPLETE")
    print(f"{'='*60}")
    print(f"  Total processed: {len(state['processed'])}")
    print(f"  Failed: {len(state['failed'])}")
    print(f"  Time: {total_time/60:.1f} min")
    print(f"  State: {STATE_FILE}")
    
    return state


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--restart", action="store_true", help="Start fresh, ignore checkpoint")
    args = parser.parse_args()
    run_full_index(resume=not args.restart)
