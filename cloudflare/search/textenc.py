"""
Text-only CLIP encoder that reproduces pipeline/embeddings.py ClipEmbedder.embed_text exactly:
open_clip ViT-L-14, pretrained "openai", built with the same default config the local pipeline
used (open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")), so QuickGELU
setting, tokenizer (77-token BPE) and L2 normalisation all match the stored image embeddings.

Only the text tower weights are shipped (text_tower.pt), so the server needs ~0.5 GB, not 1.7 GB.
"""
from __future__ import annotations

from pathlib import Path

import torch

MODEL = "ViT-L-14"


def build_text_tower():
    import open_clip
    from open_clip.model import _build_text_tower

    cfg = open_clip.get_model_config(MODEL)
    # same quick_gelu value create_model_and_transforms(MODEL, pretrained="openai") ends up with
    quick_gelu = bool(cfg.get("quick_gelu", False))
    return _build_text_tower(cfg["embed_dim"], cfg["text_cfg"], quick_gelu=quick_gelu, cast_dtype=None)


def export(out: Path) -> None:
    """Run locally: copy text-tower weights out of the full pretrained model."""
    import open_clip

    full, _, _ = open_clip.create_model_and_transforms(MODEL, pretrained="openai")
    sd = full.state_dict()
    tower = build_text_tower()
    want = tower.state_dict().keys()
    sub = {k: sd[k].clone() for k in want if k in sd}
    missing = [k for k in want if k not in sd and k != "attn_mask"]
    if missing:
        raise SystemExit(f"text tower keys missing from CLIP state dict: {missing[:5]}")
    torch.save(sub, out)
    print(f"saved {len(sub)} tensors → {out} ({out.stat().st_size / 1e6:.0f} MB)")


class TextEncoder:
    def __init__(self, weights: Path):
        import open_clip

        torch.set_grad_enabled(False)
        self.tower = build_text_tower()
        missing, unexpected = self.tower.load_state_dict(torch.load(weights, map_location="cpu"), strict=False)
        bad = [k for k in missing if k != "attn_mask"]
        if bad or unexpected:
            raise RuntimeError(f"weights mismatch: missing={bad[:5]} unexpected={unexpected[:5]}")
        self.tower.eval()
        self.tokenizer = open_clip.get_tokenizer(MODEL)

    def embed(self, text: str):
        with torch.inference_mode():          # per-call: FastAPI runs requests on worker threads
            tok = self.tokenizer([text])
            v = self.tower(tok)
            if isinstance(v, tuple):
                v = v[0]
            v = v / v.norm(dim=-1, keepdim=True)
            return v[0].float().cpu().numpy()


if __name__ == "__main__":
    import sys

    export(Path(sys.argv[1] if len(sys.argv) > 1 else "text_tower.pt"))
