"""
Visual Atlas — image collection scanner.
Walks a source folder, identifies image files, extracts metadata,
and reports format/size breakdown.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Iterator

import exifread
from PIL import Image
from PIL.ExifTags import TAGS

# Supported formats (PIL will handle the rest)
IMAGE_EXTENSIONS = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
    ".gif": "GIF",
    ".bmp": "BMP",
    ".tiff": "TIFF",
    ".tif": "TIFF",
    ".avif": "AVIF",
}

# Formats we can process vs. unsupported
SUPPORTED_FOR_DERIVATIVES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif", ".avif"}
UNSUPPORTED = {".psd", ".heic", ".heif", ".cr2", ".nef", ".arw", ".dng", ".raw"}


@dataclass
class ImageRecord:
    """A single image's metadata as collected by the scanner."""
    id: str  # UUID-like hash
    source_path: str  # Absolute path on local machine (private)
    relative_path: str  # Relative to source root
    filename: str
    extension: str
    format: str  # PIL format name
    width: int = 0
    height: int = 0
    file_size_bytes: int = 0
    source_hash: str = ""  # SHA-256 of file contents
    exif_metadata: dict = field(default_factory=dict)
    accompanying_txt: str | None = None  # Path to sibling settings .txt if exists
    created_time: str = ""
    modified_time: str = ""
    error: str | None = None


def compute_file_hash(path: str, algo: str = "sha256") -> str:
    """Compute SHA-256 hash of file contents."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        # Read in chunks for large files
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def extract_exif(path: str) -> dict:
    """Extract EXIF metadata (kept locally, not exposed publicly)."""
    try:
        with open(path, "rb") as f:
            tags = exifread.process_file(f, details=False)
        return {str(k): str(v) for k, v in tags.items()} if tags else {}
    except Exception:
        return {}


def get_image_dimensions(path: str) -> tuple[int, int]:
    """Get width and height using PIL."""
    try:
        with Image.open(path) as img:
            return img.size
    except Exception:
        return 0, 0


def find_accompanying_txt(image_path: str) -> str | None:
    """Find a sibling .txt file that matches the image (Stable Diffusion settings)."""
    p = Path(image_path)
    # Look for settings txt with same timestring prefix
    parent = p.parent
    stem = p.stem
    # Many SD outputs use timestring_settings.txt
    # Try exact name match first
    txt_candidates = list(parent.glob("*.txt"))
    for txt in txt_candidates:
        # Match by timestring prefix (first 14 chars often a timestamp)
        if stem.startswith(txt.stem.split("_")[0]) or txt.stem.startswith(stem.split("_")[0]):
            return str(txt)
    # Try: image_0.png → image_settings.txt
    base = stem.rsplit("_", 1)[0] if "_" in stem else stem
    for txt in txt_candidates:
        if txt.stem.startswith(base) or base.startswith(txt.stem.split("_")[0]):
            return str(txt)
    return None


def scan_directory(
    source_root: str,
    include_exif: bool = True,
    compute_hashes: bool = True,
    progress_callback=None,
) -> list[ImageRecord]:
    """
    Walk a directory and collect ImageRecords for all image files.
    
    Args:
        source_root: Root directory to scan
        include_exif: Whether to extract EXIF (slower)
        compute_hashes: Whether to compute SHA-256 hashes (slower for large files)
        progress_callback: Optional callable(count, total, current_path)
    
    Returns:
        List of ImageRecord objects
    """
    source_root = os.path.abspath(source_root)
    records: list[ImageRecord] = []
    
    # First pass: find all image files
    all_files: list[str] = []
    unsupported: list[str] = []
    
    for root, dirs, files in os.walk(source_root):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            full_path = os.path.join(root, f)
            if ext in IMAGE_EXTENSIONS:
                all_files.append(full_path)
            elif ext in UNSUPPORTED:
                unsupported.append(full_path)
    
    total = len(all_files)
    print(f"Found {total} image files, {len(unsupported)} unsupported files")
    if unsupported:
        print(f"Unsupported formats (skipped):")
        for u in sorted(unsupported)[:20]:
            print(f"  {u}")
        if len(unsupported) > 20:
            print(f"  ... and {len(unsupported) - 20} more")
    
    # Second pass: build records
    for i, fpath in enumerate(all_files):
        ext = os.path.splitext(fpath)[1].lower()
        rel_path = os.path.relpath(fpath, source_root)
        
        rec = ImageRecord(
            id="",
            source_path=fpath,
            relative_path=rel_path,
            filename=os.path.basename(fpath),
            extension=ext,
            format=IMAGE_EXTENSIONS.get(ext, "UNKNOWN"),
            file_size_bytes=os.path.getsize(fpath),
            created_time=datetime.fromtimestamp(os.path.getctime(fpath)).isoformat(),
            modified_time=datetime.fromtimestamp(os.path.getmtime(fpath)).isoformat(),
        )
        
        # Dimensions
        w, h = get_image_dimensions(fpath)
        rec.width = w
        rec.height = h
        
        # Hash
        if compute_hashes:
            try:
                rec.source_hash = compute_file_hash(fpath)
                rec.id = rec.source_hash[:16]  # Short ID from hash prefix
            except Exception as e:
                rec.error = f"hash_error: {e}"
        
        # EXIF
        if include_exif:
            rec.exif_metadata = extract_exif(fpath)
        
        # Accompanying txt
        rec.accompanying_txt = find_accompanying_txt(fpath)
        
        records.append(rec)
        
        if progress_callback:
            progress_callback(i + 1, total, fpath)
    
    return records


def format_breakdown(records: list[ImageRecord]) -> dict:
    """Return a dict of format -> count, total_size."""
    stats: dict[str, dict] = {}
    for r in records:
        fmt = r.format
        if fmt not in stats:
            stats[fmt] = {"count": 0, "total_bytes": 0}
        stats[fmt]["count"] += 1
        stats[fmt]["total_bytes"] += r.file_size_bytes
    
    return stats


def find_duplicates(records: list[ImageRecord]) -> dict[str, list[ImageRecord]]:
    """Find exact duplicates by source_hash."""
    by_hash: dict[str, list[ImageRecord]] = {}
    for r in records:
        if r.source_hash:
            by_hash.setdefault(r.source_hash, []).append(r)
    
    return {h: recs for h, recs in by_hash.items() if len(recs) > 1}


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m pipeline.scan <source_dir> [--no-exif] [--no-hash] [--output FILE]")
        sys.exit(1)
    
    source = sys.argv[1]
    include_exif = "--no-exif" not in sys.argv
    compute_hashes = "--no-hash" not in sys.argv
    output_file = None
    if "--output" in sys.argv:
        idx = sys.argv.index("--output")
        output_file = sys.argv[idx + 1]
    
    def progress(count, total, path):
        if count % 500 == 0 or count == total:
            print(f"\r  Scanning: {count}/{total} ({count/total*100:.1f}%)", end="", flush=True)
    
    print(f"Scanning: {source}")
    records = scan_directory(source, include_exif=include_exif, compute_hashes=compute_hashes, progress_callback=progress)
    print(f"\nDone. {len(records)} images found.")
    
    # Format breakdown
    stats = format_breakdown(records)
    print("\nFormat breakdown:")
    for fmt, info in sorted(stats.items(), key=lambda x: -x[1]["count"]):
        print(f"  {fmt:8s}: {info['count']:6d} files, {info['total_bytes']/1e9:.2f} GB")
    
    # Duplicates
    dups = find_duplicates(records)
    if dups:
        print(f"\nDuplicate groups: {len(dups)} (total {sum(len(v) for v in dups.values())} files)")
    else:
        print("\nNo exact duplicates found.")
    
    # Output
    if output_file:
        data = [asdict(r) for r in records]
        with open(output_file, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"\nRecords saved to: {output_file}")
    
    return records


if __name__ == "__main__":
    main()
