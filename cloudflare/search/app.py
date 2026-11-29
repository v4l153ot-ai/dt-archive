"""
DT ARCHIVE — hosted text-search service (Fly.io).

POST /api/{set}/search {"query": "...", "limit": 50, "offset": 0}
GET  /health

Text is encoded with the exact CLIP ViT-L-14 (openai) text tower used to embed the images
locally (verified bit-identical), then ranked by cosine against the published image
embeddings. Everything else on the site is static JSON / images on Cloudflare R2.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from textenc import TextEncoder

B = Path(os.environ.get("BUNDLE", "/app/bundle"))
SETS = ("archive", "mood")
RATE = int(os.environ.get("RATE_LIMIT", "120"))
ORIGINS = os.environ.get("ALLOWED_ORIGINS", "*").split(",")

app = FastAPI(title="DT ARCHIVE search", docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["content-type"])

EMB: dict[str, np.ndarray] = {}
IDS: dict[str, list[str]] = {}
enc: TextEncoder | None = None
boot = time.time()
_rl: dict[str, deque] = {}
_lock = threading.Lock()


@app.on_event("startup")
def load():
    global enc
    t0 = time.time()
    for s in SETS:
        ids = json.loads((B / f"{s}_ids.json").read_text())
        EMB[s] = np.fromfile(B / f"{s}_emb.f16", dtype=np.float16).reshape(len(ids), 768).astype(np.float32)
        IDS[s] = ids
    enc = TextEncoder(B / "text_tower.pt")
    vec(" warm up ")
    print(f"ready in {time.time() - t0:.1f}s · " + ", ".join(f"{s}={len(IDS[s])}" for s in SETS), flush=True)


@lru_cache(maxsize=4000)
def vec(text: str) -> np.ndarray:
    return enc.embed(text)  # type: ignore[union-attr]


class Q(BaseModel):
    query: str
    limit: int = 50
    offset: int = 0


def limit(req: Request):
    ip = req.headers.get("fly-client-ip") or req.headers.get("cf-connecting-ip") or (req.client.host if req.client else "?")
    now = time.time()
    with _lock:
        dq = _rl.setdefault(ip, deque())
        while dq and now - dq[0] > 60:
            dq.popleft()
        if len(dq) >= RATE:
            raise HTTPException(429, "Rate limit exceeded — try again in a minute.")
        dq.append(now)


@app.get("/health")
def health():
    return {"status": "ok" if enc else "loading", "model": "ViT-L-14/openai", "uptime_s": round(time.time() - boot),
            "sets": {s: len(IDS.get(s, [])) for s in SETS}, "cache": vec.cache_info()._asdict()}


@app.post("/api/{dataset}/search")
def search(dataset: str, q: Q, request: Request):
    if dataset not in EMB:
        raise HTTPException(404, "Unknown dataset")
    limit(request)
    text = q.query.strip()
    if not text:
        raise HTTPException(400, "Query cannot be empty")
    if len(text) > 500:
        raise HTTPException(400, "Query too long (max 500 chars)")
    n = max(1, min(q.limit, 500))
    off = max(0, min(q.offset, 5000))
    E, ids = EMB[dataset], IDS[dataset]
    s = E @ vec(text)
    k = min(len(s), off + n)
    top = np.argpartition(-s, k - 1)[:k] if k < len(s) else np.arange(len(s))
    top = top[np.argsort(-s[top])][off:off + n]
    return {"query": text, "results": [{"image_id": ids[i], "score": float(s[i])} for i in top],
            "total": len(ids), "limit": n, "offset": off}
