"""
Visual Atlas — Tag suggestion module.
Uses CLIP zero-shot classification to suggest structured tags.
No external API — all local on MPS.
Tags are suggestions, separate from manually confirmed tags.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.embeddings import ClipEmbedder

# ─── Tag Taxonomy ──────────────────────────────────────────────
# Each category has candidate values with text prompts for CLIP.
# CLIP scores each prompt against the image embedding.

TAG_TAXONOMY: dict[str, dict[str, str]] = {
    "subject": {
        "UFO / spacecraft": "a UFO spaceship flying saucer alien spacecraft",
        "architecture / building": "architecture building structure architectural rendering",
        "nature / landscape": "nature landscape trees forest mountains greenery",
        "portrait / figure": "portrait human figure person face",
        "abstract / pattern": "abstract geometric pattern sacred geometry mandala",
        "interior / space": "interior design room indoor space",
        "cityscape / urban": "city urban cityscape buildings street",
        "cosmic / space": "cosmic outer space stars galaxy nebula celestial",
        "fantasy / surreal": "fantasy surreal dreamscape otherworldly mystical",
        "technology / sci-fi": "technology science fiction futuristic cyberpunk digital",
    },
    "medium": {
        "digital art": "digital art illustration render",
        "3D render": "3D render CGI 3D model visualization",
        "painting": "painting traditional art painted canvas",
        "photograph": "photograph photo realistic photography",
        "collage / mixed": "collage mixed media composite",
        "drawing / sketch": "drawing sketch pencil line art",
    },
    "visual_style": {
        "minimalist": "minimalist clean simple minimal",
        "ornate / detailed": "ornate detailed elaborate intricate baroque",
        "vintage / retro": "vintage retro 70s nostalgic aged",
        "futuristic": "futuristic modern sleek advanced",
        "psychedelic": "psychedelic trippy vibrant colorful swirling",
        "sacred geometry": "sacred geometry symmetrical mandala pattern",
        "sci-fi illustration": "sci-fi illustration science fiction concept art",
        "vaporwave / aesthetic": "vaporwave aesthetic retro futuristic glazed",
    },
    "materials": {
        "metal / chrome": "metal chrome steel metallic shiny",
        "glass / transparent": "glass transparent crystal clear",
        "organic / natural": "organic natural biophilic living green",
        "concrete / brutalist": "concrete brutalist raw stone",
        "light / glowing": "light glowing luminescent neon illuminated",
        "stone / rock": "stone rock mineral earthy",
    },
    "palette": {
        "warm tones": "warm tones red orange yellow golden",
        "cool tones": "cool tones blue cyan teal",
        "monochrome": "monochrome black white grayscale",
        "vibrant / saturated": "vibrant saturated colorful bright",
        "muted / pastel": "muted pastel soft gentle faded",
        "dark / moody": "dark moody deep shadows low key",
        "neon / electric": "neon electric vivid synthetic",
        "earth tones": "earth tones brown green natural organic",
    },
    "lighting": {
        "dramatic / high contrast": "dramatic high contrast chiaroscuro",
        "soft / diffused": "soft diffused gentle even lighting",
        "backlit / silhouette": "backlit silhouette rim light",
        "golden hour": "golden hour warm sunset glow",
        "studio / artificial": "studio artificial controlled lighting",
        "ambient / atmospheric": "ambient atmospheric foggy misty",
        "neon / glow": "neon glow bioluminescent illuminated",
    },
    "composition": {
        "centered / symmetrical": "centered symmetrical balanced radial composition",
        "wide / landscape": "wide landscape panoramic expansive",
        "close-up / macro": "close-up macro detailed intimate",
        "aerial / overhead": "aerial overhead top-down bird's eye",
        "layered / depth": "layered depth foreground background",
        "pattern / grid": "pattern grid repetitive tiled",
    },
    "environment": {
        "indoor / interior": "indoor interior enclosed space",
        "outdoor / landscape": "outdoor landscape nature environment",
        "space / void": "space void cosmic celestial void",
        "urban / city": "urban city street built environment",
        "fantasy / dreamscape": "fantasy dreamscape otherworldly imaginary",
        "underwater / submerged": "underwater submerged aquatic deep",
    },
    "mood": {
        "serene / peaceful": "serene peaceful calm tranquil meditative",
        "mysterious / enigmatic": "mysterious enigmatic cryptic",
        "energetic / dynamic": "energetic dynamic vibrant alive",
        "melancholic / somber": "melancholic somber moody sad",
        "eerie / uncanny": "eerie uncanny unsettling strange",
        "majestic / grand": "majestic grand epic awe-inspiring",
        "nostalgic / dreamy": "nostalgic dreamy wistful memory",
        "futuristic / visionary": "futuristic visionary advanced progressive",
    },
}

# Flatten for batch processing
ALL_PROMPTS: list[str] = []
PROMPT_INDEX: list[tuple[str, str]] = []  # (category, tag_name)
for category, tags in TAG_TAXONOMY.items():
    for tag_name, prompt in tags.items():
        ALL_PROMPTS.append(prompt)
        PROMPT_INDEX.append((category, tag_name))

# Precompute text embeddings for all prompts
_text_embeddings: Optional[np.ndarray] = None


def get_text_embeddings(embedder: ClipEmbedder) -> np.ndarray:
    """Get or compute cached text embeddings for all tag prompts."""
    global _text_embeddings
    if _text_embeddings is not None:
        return _text_embeddings

    print(f"[Tagger] Computing text embeddings for {len(ALL_PROMPTS)} tag prompts...")
    embeddings = []
    for prompt in ALL_PROMPTS:
        emb, _ = embedder.embed_text(prompt)
        embeddings.append(emb)

    _text_embeddings = np.array(embeddings, dtype=np.float32)
    print(f"[Tagger] Text embeddings cached: {_text_embeddings.shape}")
    return _text_embeddings


def suggest_tags(
    image_embedding: list[float],
    embedder: ClipEmbedder,
    top_k: int = 3,
    min_score: float = 0.15,
) -> list[dict[str, str]]:
    """
    Suggest tags for an image based on its CLIP embedding.
    Returns list of {category, value} sorted by confidence.
    """
    text_embs = get_text_embeddings(embedder)
    img_vec = np.array(image_embedding, dtype=np.float32)

    # Compute similarity with all prompts
    sims = text_embs @ img_vec

    # Group by category, pick top tag per category
    category_best: dict[str, tuple[str, float]] = {}
    for i, (category, tag_name) in enumerate(PROMPT_INDEX):
        score = float(sims[i])
        if category not in category_best or score > category_best[category][1]:
            category_best[category] = (tag_name, score)

    # Sort categories by score, take top_k
    sorted_cats = sorted(category_best.items(), key=lambda x: -x[1][1])

    tags = []
    for category, (tag_name, score) in sorted_cats[:top_k]:
        if score >= min_score:
            tags.append({"category": category, "value": tag_name, "score": round(score, 4)})

    return tags


def suggest_caption(
    image_embedding: list[float],
    embedder: ClipEmbedder,
    source_prompt: str = "",
) -> str:
    """
    Generate a simple caption from the top tags + source prompt.
    Does not invent identities, locations, ownership, or attribution.
    """
    tags = suggest_tags(image_embedding, embedder, top_k=5, min_score=0.12)

    if not tags:
        if source_prompt:
            # Use a cleaned version of the source prompt
            return source_prompt[:200]
        return ""

    # Build caption from top tags
    parts = [t["value"] for t in tags[:3]]
    caption = " — ".join(parts)

    if source_prompt:
        caption = f"{caption}. Original prompt: {source_prompt[:150]}"

    return caption


def tag_all_images(state_file: str, output_file: str):
    """Tag all images from checkpoint state."""
    with open(state_file) as f:
        state = json.load(f)

    embedder = ClipEmbedder()
    # Warm up text embeddings
    _ = get_text_embeddings(embedder)

    results = {}
    for i, item in enumerate(state.get("processed", [])):
        if item.get("embedding"):
            img_id = item["id"]
            tags = suggest_tags(item["embedding"], embedder)
            caption = suggest_caption(item["embedding"], embedder, item.get("source_prompt", ""))
            results[img_id] = {
                "suggested_tags": tags,
                "suggested_caption": caption,
            }
        if (i + 1) % 100 == 0:
            print(f"  Tagged {i+1}/{len(state.get('processed', []))}")

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Tags saved: {output_file} ({len(results)} images)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    from pipeline import config as C
    parser.add_argument("--state", default=str(C.STATE_FILE))
    parser.add_argument("--output", default=str(C.CHECKPOINTS / "suggested_tags.json"))
    args = parser.parse_args()
    tag_all_images(args.state, args.output)
