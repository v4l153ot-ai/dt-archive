"""
Visual Atlas — CLIP image embedding generator.
Uses open_clip with MPS (Metal Performance Shaders) on Apple Silicon.
Records model version, preprocessing, and normalization.
"""
from __future__ import annotations

import time
from typing import Optional

import torch
import open_clip
from PIL import Image
from PIL import ImageOps

# Model configuration — recorded for reproducibility
MODEL_CONFIG = {
    "model_name": "ViT-L-14",
    "pretrained": "openai",
    "embedding_dim": 768,
    "image_size": 224,
    "normalization_mean": [0.48145466, 0.4578275, 0.40821073],
    "normalization_std": [0.2686295, 0.26130258, 0.27577711],
}


class ClipEmbedder:
    """
    CLIP image/text embedder using open_clip.
    Uses MPS on Apple Silicon when available.
    """
    
    def __init__(self, model_name: str = "ViT-L-14", pretrained: str = "openai", device: str = "auto"):
        self.model_name = model_name
        self.pretrained = pretrained
        self.config = {
            **MODEL_CONFIG,
            "model_name": model_name,
            "pretrained": pretrained,
        }
        
        # Determine device
        if device == "auto":
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        print(f"[ClipEmbedder] Loading {model_name} ({pretrained}) on {self.device}...")
        load_start = time.time()
        
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Tokenizer for text queries
        self.tokenizer = open_clip.get_tokenizer(model_name)
        
        self.load_time = time.time() - load_start
        print(f"[ClipEmbedder] Loaded in {self.load_time:.1f}s")
        print(f"[ClipEmbedder] Embedding dim: {self.config['embedding_dim']}")
        
        # Warm up MPS
        if self.device == "mps":
            with torch.no_grad():
                dummy = torch.randn(1, 3, self.config["image_size"], self.config["image_size"]).to(self.device)
                _ = self.model.encode_image(dummy)
            print(f"[ClipEmbedder] MPS warmed up")
    
    @torch.no_grad()
    def embed_image(self, image_path: str) -> tuple[list[float], float]:
        """
        Embed a single image.
        Returns (embedding_vector, time_seconds).
        """
        t0 = time.time()
        
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            image_input = self.preprocess(img).unsqueeze(0).to(self.device)
        
        with torch.autocast(self.device, enabled=(self.device in ("mps", "cuda"))):
            embedding = self.model.encode_image(image_input)
        
        # Normalize embedding
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        vec = embedding.squeeze().cpu().float().tolist()
        
        return vec, time.time() - t0
    
    @torch.no_grad()
    def embed_images_batch(
        self, image_paths: list[str], batch_size: int = 32
    ) -> tuple[list[list[float]], float, list[str]]:
        """
        Embed images in batches for efficiency.
        Returns (embeddings, total_time, errors).
        """
        all_embeddings: list[list[float]] = []
        errors: list[str] = []
        t0 = time.time()
        
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i:i + batch_size]
            images = []
            valid_indices = []
            
            for j, p in enumerate(batch):
                try:
                    with Image.open(p) as img:
                        img = ImageOps.exif_transpose(img)
                        if img.mode != "RGB":
                            img = img.convert("RGB")
                        images.append(self.preprocess(img))
                        valid_indices.append(j)
                except Exception as e:
                    errors.append(f"{p}: {e}")
            
            if not images:
                continue
            
            image_tensor = torch.stack(images).to(self.device)
            
            with torch.autocast(self.device, enabled=(self.device in ("mps", "cuda"))):
                embeddings = self.model.encode_image(image_tensor)
            
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            vecs = embeddings.cpu().float().tolist()
            
            for k, vec in enumerate(vecs):
                all_embeddings.append(vec)
        
        return all_embeddings, time.time() - t0, errors
    
    @torch.no_grad()
    def embed_text(self, text: str) -> tuple[list[float], float]:
        """
        Embed a text query for semantic search.
        Returns (embedding_vector, time_seconds).
        """
        t0 = time.time()
        tokens = self.tokenizer([text]).to(self.device)
        
        with torch.autocast(self.device, enabled=(self.device in ("mps", "cuda"))):
            embedding = self.model.encode_text(tokens)
        
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        vec = embedding.squeeze().cpu().float().tolist()
        
        return vec, time.time() - t0
    
    def get_config(self) -> dict:
        """Return model configuration for reproducibility."""
        return {
            **self.config,
            "device": self.device,
            "torch_version": torch.__version__,
        }
