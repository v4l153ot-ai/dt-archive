"""
Visual Atlas — derivative generation.
Creates thumbnails, medium previews, and optimized AVIF/WebP derivatives.
Strips GPS and unnecessary EXIF from public derivatives.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True, ImageOps
import pillow_avif  # noqa: F401 — registers AVIF support

# Derivative sizes
THUMB_SIZE = (200, 200)       # Small thumbnail for grid/map
PREVIEW_SIZE = (800, 800)     # Medium preview for detail view
LARGE_SIZE = (1600, 1600)     # Large preview for full detail (optional)

# Quality settings
AVIF_QUALITY = 50             # AVIF quality (lower = smaller)
WEBP_QUALITY = 80             # WebP quality fallback
JPEG_QUALITY = 85             # JPEG fallback


def generate_derivatives(
    source_path: str,
    output_dir: str,
    image_id: str,
    generate_avif: bool = True,
    generate_webp: bool = False,
    generate_large: bool = False,
) -> dict[str, str]:
    """
    Generate derivative images from a source image.
    
    Returns dict of derivative type -> relative path within output_dir.
    All derivatives strip EXIF metadata (privacy).
    """
    paths: dict[str, str] = {}
    
    try:
        with Image.open(source_path) as img:
            # Apply EXIF orientation, first frame of animations
            try:
                img.seek(0)
            except Exception:
                pass
            img = ImageOps.exif_transpose(img)

            # Flatten to RGB (palette/alpha/CMYK/16-bit → JPEG-safe); transparency onto the site background
            if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (11, 11, 12))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                img = bg
            elif img.mode != "RGB":
                img = img.convert("RGB")
            rgb_img = img
            
            base_dir = Path(output_dir) / image_id[:2]  # Sharded by hash prefix
            base_dir.mkdir(parents=True, exist_ok=True)
            
            # Thumbnail
            thumb = img.copy()
            thumb.thumbnail(THUMB_SIZE, Image.Resampling.LANCZOS)
            thumb_path = base_dir / f"{image_id}_thumb.jpg"
            thumb.save(thumb_path, "JPEG", quality=JPEG_QUALITY, optimize=True)
            paths["thumb"] = str(thumb_path)
            
            # Preview (medium)
            preview = img.copy()
            preview.thumbnail(PREVIEW_SIZE, Image.Resampling.LANCZOS)
            preview_path = base_dir / f"{image_id}_preview.jpg"
            preview.save(preview_path, "JPEG", quality=JPEG_QUALITY, optimize=True)
            paths["preview"] = str(preview_path)
            
            # Large preview (optional)
            if generate_large:
                large = img.copy()
                large.thumbnail(LARGE_SIZE, Image.Resampling.LANCZOS)
                large_path = base_dir / f"{image_id}_large.jpg"
                large.save(large_path, "JPEG", quality=90, optimize=True)
                paths["large"] = str(large_path)
            
            # AVIF derivative (best compression)
            if generate_avif:
                avif_img = rgb_img.copy()
                avif_img.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
                avif_path = base_dir / f"{image_id}.avif"
                avif_img.save(avif_path, "AVIF", quality=AVIF_QUALITY)
                paths["avif"] = str(avif_path)
            
            # WebP fallback
            if generate_webp:
                webp_img = rgb_img.copy()
                webp_img.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
                webp_path = base_dir / f"{image_id}.webp"
                webp_img.save(webp_path, "WEBP", quality=WEBP_QUALITY, method=6)
                paths["webp"] = str(webp_path)
    
    except Exception as e:
        raise RuntimeError(f"Failed to generate derivatives for {source_path}: {e}")
    
    return paths


def get_derivative_sizes(paths: dict[str, str]) -> dict[str, int]:
    """Get file sizes of generated derivatives."""
    return {k: os.path.getsize(v) for k, v in paths.items() if os.path.exists(v)}
