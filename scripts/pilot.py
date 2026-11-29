#!/usr/bin/env python3
"""
Visual Atlas — Pilot run.
Processes 200 representative images from the collection.
Measures: processing time, derivative sizes, embedding quality,
tagging quality, search latency, memory consumption.
"""
from __future__ import annotations

import gc
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.scan import scan_directory, format_breakdown, find_duplicates, ImageRecord, get_image_dimensions, compute_file_hash, find_accompanying_txt
from pipeline.derivatives import generate_derivatives, get_derivative_sizes
from pipeline.embeddings import ClipEmbedder

# ─── Configuration ──────────────────────────────────────────────
SOURCE_DIR = os.path.expanduser("~/Documents/DYLAN AI ART")
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DERIVATIVES_DIR = os.path.join(PROJECT_DIR, "derivatives")
PILOT_DIR = os.path.join(PROJECT_DIR, "pilot")
LOGS_DIR = os.path.join(PROJECT_DIR, "logs")
PILOT_SIZE = 200
BATCH_SIZE = 16  # Smaller batches for MPS stability

os.makedirs(PILOT_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(DERIVATIVES_DIR, exist_ok=True)


def get_memory_usage() -> dict:
    """Get current memory usage (macOS)."""
    import resource
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "rss_mb": rusage.ru_maxrss / 1024 / 1024,  # macOS reports in bytes
        "user_time_s": rusage.ru_utime,
        "sys_time_s": rusage.ru_stime,
    }


def select_pilot_sample(all_records: list, n: int, seed: int = 42) -> list:
    """Select a representative stratified sample across subdirectories."""
    # Group by subdirectory
    by_dir: dict[str, list] = {}
    for r in all_records:
        subdir = os.path.dirname(r.relative_path) or "root"
        by_dir.setdefault(subdir, []).append(r)
    
    # Proportional sampling per directory, min 1 per dir
    total = sum(len(v) for v in by_dir.values())
    sample = []
    for subdir, recs in sorted(by_dir.items()):
        n_dir = max(1, round(n * len(recs) / total))
        n_dir = min(n_dir, len(recs))
        random.seed(seed)
        sample.extend(random.sample(recs, n_dir))
    
    # Trim or extend
    if len(sample) > n:
        random.seed(seed)
        sample = random.sample(sample, n)
    elif len(sample) < n:
        remaining = [r for r in all_records if r not in sample]
        random.seed(seed)
        sample.extend(random.sample(remaining, min(n - len(sample), len(remaining))))
    
    return sample[:n]


def run_pilot():
    """Run the full pilot pipeline."""
    print("=" * 70)
    print("VISUAL ATLAS — PILOT RUN")
    print(f"Source: {SOURCE_DIR}")
    print(f"Pilot size: {PILOT_SIZE} images")
    print(f"Started: {datetime.now().isoformat()}")
    print("=" * 70)
    
    results: dict = {
        "start_time": datetime.now().isoformat(),
        "config": {
            "source_dir": SOURCE_DIR,
            "pilot_size": PILOT_SIZE,
            "batch_size": BATCH_SIZE,
            "platform": sys.platform,
        },
    }
    
    # ─── Phase 1: Scan (without hashes — just discover files) ──
    print("\n[1/6] Scanning source directory (metadata only, no hashing)...")
    t_scan_start = time.time()
    
    records = scan_directory(
        SOURCE_DIR,
        include_exif=False,
        compute_hashes=False,  # Skip hashing for full scan — hash only pilot
        progress_callback=lambda c, t, p: print(f"\r  Scanning: {c}/{t}", end="", flush=True) if c % 2000 == 0 else None,
    )
    scan_time = time.time() - t_scan_start
    print(f"\n  Scanned {len(records)} images in {scan_time:.1f}s")
    
    stats = format_breakdown(records)
    print(f"  Format breakdown: {json.dumps({k: v['count'] for k, v in stats.items()})}")
    
    results["scan"] = {
        "total_images": len(records),
        "scan_time_s": round(scan_time, 2),
        "format_counts": {k: v["count"] for k, v in stats.items()},
        "format_sizes_gb": {k: round(v["total_bytes"] / 1e9, 3) for k, v in stats.items()},
    }
    
    # ─── Phase 2: Select pilot sample + hash only those ────────
    print(f"\n[2/6] Selecting {PILOT_SIZE} representative images + hashing...")
    pilot_records = select_pilot_sample(records, PILOT_SIZE)
    dirs_represented = len(set(os.path.dirname(r.relative_path) for r in pilot_records))
    print(f"  Selected from {dirs_represented} subdirectories")
    
    # Hash only the pilot records
    t_hash_start = time.time()
    for i, rec in enumerate(pilot_records):
        try:
            rec.source_hash = compute_file_hash(rec.source_path)
            rec.id = rec.source_hash[:16]
        except Exception as e:
            rec.error = f"hash_error: {e}"
        if (i + 1) % 50 == 0:
            print(f"    Hashed {i+1}/{PILOT_SIZE}")
    hash_time = time.time() - t_hash_start
    print(f"  Hashed {PILOT_SIZE} files in {hash_time:.1f}s")
    
    results["hashing"] = {
        "pilot_size": PILOT_SIZE,
        "hash_time_s": round(hash_time, 2),
        "per_file_ms": round(hash_time / PILOT_SIZE * 1000, 1),
    }
    
    # Save pilot manifest
    pilot_manifest_path = os.path.join(PILOT_DIR, "pilot_manifest.json")
    with open(pilot_manifest_path, "w") as f:
        json.dump([{
            "id": r.id,
            "relative_path": r.relative_path,
            "width": r.width,
            "height": r.height,
            "format": r.format,
            "file_size_bytes": r.file_size_bytes,
            "source_hash": r.source_hash,
        } for r in pilot_records], f, indent=2)
    print(f"  Manifest saved: {pilot_manifest_path}")
    
    # ─── Phase 3: Generate derivatives ──────────────────────────
    print(f"\n[3/6] Generating derivatives (thumbnails, previews, AVIF)...")
    t_deriv_start = time.time()
    derivative_stats: dict[str, list] = {"thumb_size": [], "preview_size": [], "avif_size": []}
    derivative_errors: list[str] = []
    
    for i, rec in enumerate(pilot_records):
        try:
            d_paths = generate_derivatives(
                rec.source_path,
                DERIVATIVES_DIR,
                rec.id,
                generate_avif=True,
                generate_webp=False,
            )
            d_sizes = get_derivative_sizes(d_paths)
            if "thumb" in d_sizes:
                derivative_stats["thumb_size"].append(d_sizes["thumb"])
            if "preview" in d_sizes:
                derivative_stats["preview_size"].append(d_sizes["preview"])
            if "avif" in d_sizes:
                derivative_stats["avif_size"].append(d_sizes["avif"])
        except Exception as e:
            derivative_errors.append(f"{rec.id}: {e}")
        
        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{PILOT_SIZE} derivatives generated")
    
    deriv_time = time.time() - t_deriv_start
    mem_post_deriv = get_memory_usage()
    
    # Calculate derivative statistics
    def mean(lst):
        return sum(lst) / len(lst) if lst else 0
    
    total_original = sum(r.file_size_bytes for r in pilot_records)
    total_thumb = sum(derivative_stats["thumb_size"])
    total_preview = sum(derivative_stats["preview_size"])
    total_avif = sum(derivative_stats["avif_size"])
    
    print(f"  Derivatives generated in {deriv_time:.1f}s")
    print(f"  Avg thumb: {mean(derivative_stats['thumb_size'])/1024:.1f} KB")
    print(f"  Avg preview: {mean(derivative_stats['preview_size'])/1024:.1f} KB")
    print(f"  Avg AVIF: {mean(derivative_stats['avif_size'])/1024:.1f} KB")
    print(f"  Compression ratio: {total_avif/total_original:.1%} of original")
    if derivative_errors:
        print(f"  Errors: {len(derivative_errors)}")
    
    results["derivatives"] = {
        "time_s": round(deriv_time, 2),
        "avg_thumb_kb": round(mean(derivative_stats["thumb_size"]) / 1024, 1),
        "avg_preview_kb": round(mean(derivative_stats["preview_size"]) / 1024, 1),
        "avg_avif_kb": round(mean(derivative_stats["avif_size"]) / 1024, 1),
        "compression_ratio": round(total_avif / total_original, 4) if total_original else 0,
        "total_original_mb": round(total_original / 1e6, 1),
        "total_derivatives_mb": round((total_thumb + total_preview + total_avif) / 1e6, 1),
        "errors": len(derivative_errors),
        "per_image_time_ms": round(deriv_time / PILOT_SIZE * 1000, 1),
    }
    
    # ─── Phase 4: Generate embeddings ───────────────────────────
    print(f"\n[4/6] Loading CLIP model and generating embeddings...")
    t_model_start = time.time()
    
    embedder = ClipEmbedder()
    model_load_time = time.time() - t_model_start
    
    print(f"  Model loaded in {model_load_time:.1f}s")
    print(f"  Generating embeddings for {PILOT_SIZE} images...")
    
    t_embed_start = time.time()
    all_embeddings: list[list[float]] = []
    all_errors: list[str] = []
    
    # Process in batches
    for i in range(0, len(pilot_records), BATCH_SIZE):
        batch = pilot_records[i:i + BATCH_SIZE]
        batch_paths = [r.source_path for r in batch]
        embs, _, errs = embedder.embed_images_batch(batch_paths, batch_size=len(batch_paths))
        all_embeddings.extend(embs)
        all_errors.extend(errs)
        
        progress = min(i + BATCH_SIZE, len(pilot_records))
        if progress % 50 == 0 or progress >= len(pilot_records):
            print(f"    {progress}/{PILOT_SIZE} embeddings")
    
    embed_time = time.time() - t_embed_start
    mem_post_embed = get_memory_usage()
    
    print(f"  Embeddings generated in {embed_time:.1f}s")
    print(f"  Embedding dim: {len(all_embeddings[0]) if all_embeddings else 0}")
    print(f"  Errors: {len(all_errors)}")
    
    # Save embeddings
    embeddings_path = os.path.join(PILOT_DIR, "pilot_embeddings.json")
    embedding_metadata = {
        "model_config": embedder.get_config(),
        "count": len(all_embeddings),
        "dim": len(all_embeddings[0]) if all_embeddings else 0,
        "time_s": round(embed_time, 2),
        "per_image_ms": round(embed_time / len(pilot_records) * 1000, 1),
    }
    with open(embeddings_path, "w") as f:
        json.dump({
            "metadata": embedding_metadata,
            "embeddings": all_embeddings,
            "image_ids": [r.id for r in pilot_records],
        }, f)
    
    results["embeddings"] = embedding_metadata
    results["embeddings"]["model_load_time_s"] = round(model_load_time, 1)
    results["embeddings"]["peak_rss_mb"] = round(mem_post_embed["rss_mb"], 1)
    results["embeddings"]["errors"] = len(all_errors)
    
    # ─── Phase 5: Similarity search test ────────────────────────
    print(f"\n[5/6] Testing similarity search latency...")
    import numpy as np
    
    if all_embeddings:
        emb_array = np.array(all_embeddings, dtype=np.float32)
        
        # Test 1: Image-to-image similarity
        t0 = time.time()
        query_vec = emb_array[0]
        sims = emb_array @ query_vec
        top5_idx = np.argsort(sims)[::-1][:6]
        image_search_time = (time.time() - t0) * 1000
        
        # Test 2: Text-to-image similarity
        test_queries = ["UFO spaceship", "meditation zen garden", "surreal psychedelic art", "architecture building"]
        text_search_times = []
        
        for query in test_queries:
            t0 = time.time()
            text_emb, _ = embedder.embed_text(query)
            text_vec = np.array(text_emb, dtype=np.float32)
            text_sims = emb_array @ text_vec
            top5_text = np.argsort(text_sims)[::-1][:5]
            text_search_times.append((time.time() - t0) * 1000)
        
        avg_text_search = sum(text_search_times) / len(text_search_times)
        
        print(f"  Image-to-image: {image_search_time:.2f}ms")
        print(f"  Text-to-image (avg): {avg_text_search:.2f}ms")
        
        results["search_latency"] = {
            "image_to_image_ms": round(image_search_time, 2),
            "text_to_image_avg_ms": round(avg_text_search, 2),
            "text_to_image_per_query_ms": [round(t, 2) for t in text_search_times],
            "test_queries": test_queries,
        }
        
        # Quality check: show top matches for each query
        print(f"\n  Text search quality check:")
        for i, query in enumerate(test_queries):
            text_emb, _ = embedder.embed_text(query)
            text_vec = np.array(text_emb, dtype=np.float32)
            sims = emb_array @ text_vec
            top_idx = np.argmax(sims)
            top_score = float(sims[top_idx])
            matched_img = pilot_records[top_idx]
            print(f"    '{query}' -> top: {matched_img.filename[:60]}... (score: {top_score:.4f})")
    
    # ─── Phase 6: UMAP layout test ──────────────────────────────
    print(f"\n[6/6] Testing UMAP layout computation...")
    try:
        import umap
        t_umap_start = time.time()
        reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
        layout_2d = reducer.fit_transform(emb_array)
        umap_time = time.time() - t_umap_start
        print(f"  UMAP completed in {umap_time:.1f}s for {len(emb_array)} points")
        
        # Save layout
        layout_path = os.path.join(PILOT_DIR, "pilot_umap.json")
        with open(layout_path, "w") as f:
            json.dump({
                "image_ids": [r.id for r in pilot_records],
                "coords": layout_2d.tolist(),
                "time_s": round(umap_time, 2),
                "n_neighbors": 15,
                "min_dist": 0.1,
            }, f)
        
        results["umap"] = {
            "time_s": round(umap_time, 2),
            "n_points": len(emb_array),
            "per_point_ms": round(umap_time / len(emb_array) * 1000, 1),
        }
    except Exception as e:
        print(f"  UMAP error: {e}")
        results["umap"] = {"error": str(e)}
    
    # ─── Final memory check ─────────────────────────────────────
    final_mem = get_memory_usage()
    results["memory"] = {
        "peak_rss_mb": round(final_mem["rss_mb"], 1),
    }
    
    # ─── Extrapolation estimates ────────────────────────────────
    total_images = len(records)
    pilot_n = len(pilot_records)
    
    # Time per image for each phase
    deriv_per = results["derivatives"]["per_image_time_ms"] / 1000
    embed_per = results["embeddings"]["per_image_ms"] / 1000
    hash_per = results["hashing"]["per_file_ms"] / 1000
    
    # Full run estimates
    est_hash_full = hash_per * total_images
    est_deriv_full = deriv_per * total_images
    est_embed_full = embed_per * total_images
    est_total = est_hash_full + est_deriv_full + est_embed_full + scan_time
    
    # Storage estimates
    deriv_per_image_kb = (
        results["derivatives"]["avg_thumb_kb"] +
        results["derivatives"]["avg_preview_kb"] +
        results["derivatives"]["avg_avif_kb"]
    )
    est_deriv_storage_gb = deriv_per_image_kb * total_images / 1e6
    est_embeddings_storage_mb = (results["embeddings"]["dim"] * 4 * total_images) / 1e6
    
    # UMAP time estimate
    umap_per = results.get("umap", {}).get("per_point_ms", 0)
    umap_est_min = umap_per * total_images / 1000 / 60 if umap_per else 0
    
    results["extrapolation"] = {
        "total_images": total_images,
        "est_hashing_time_min": round(est_hash_full / 60, 1),
        "est_derivatives_time_min": round(est_deriv_full / 60, 1),
        "est_embeddings_time_min": round(est_embed_full / 60, 1),
        "est_total_pipeline_time_min": round(est_total / 60, 1),
        "est_derivatives_storage_gb": round(est_deriv_storage_gb, 2),
        "est_embeddings_storage_mb": round(est_embeddings_storage_mb, 1),
        "umap_est_time_min": round(umap_est_min, 1),
    }
    
    # ─── Save results ───────────────────────────────────────────
    results["end_time"] = datetime.now().isoformat()
    results["total_pilot_time_s"] = round(time.time() - t_scan_start, 1)
    
    results_path = os.path.join(PILOT_DIR, "pilot_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "=" * 70)
    print("PILOT COMPLETE")
    print("=" * 70)
    print(f"\nResults saved: {results_path}")
    print(f"\nKey metrics:")
    print(f"  Scan: {results['scan']['scan_time']}s for {results['scan']['total_images']} files")
    print(f"  Hash: {results['hashing']['hash_time_s']}s for {PILOT_SIZE} files ({results['hashing']['per_file_ms']}ms/file)")
    print(f"  Derivatives: {results['derivatives']['per_image_time_ms']}ms/image, "
          f"{results['derivatives']['compression_ratio']:.1%} compression")
    print(f"  Embeddings: {results['embeddings']['per_image_ms']}ms/image, "
          f"{results['embeddings']['dim']}-d, {results['embeddings']['peak_rss_mb']}MB RSS")
    print(f"  Text search: {results['search_latency']['text_to_image_avg_ms']}ms avg")
    if "umap" in results and "time_s" in results["umap"]:
        print(f"  UMAP: {results['umap']['time_s']}s for {results['umap']['n_points']} points")
    print(f"\nFull collection estimate ({total_images} images):")
    print(f"  Hashing: {results['extrapolation']['est_hashing_time_min']}min")
    print(f"  Derivatives: {results['extrapolation']['est_derivatives_time_min']}min, "
          f"{results['extrapolation']['est_derivatives_storage_gb']}GB storage")
    print(f"  Embeddings: {results['extrapolation']['est_embeddings_time_min']}min, "
          f"{results['extrapolation']['est_embeddings_storage_mb']}MB storage")
    print(f"  Total pipeline: ~{results['extrapolation']['est_total_pipeline_time_min']}min")
    print(f"  UMAP layout: ~{results['extrapolation']['umap_est_time_min']}min")
    
    return results


if __name__ == "__main__":
    run_pilot()
