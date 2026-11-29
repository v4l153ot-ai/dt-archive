"""
DT ARCHIVE — Search API + site server (multi-dataset).

Datasets (pipeline/config.py): archive (DYLAN AI ART), mood (RESEARCH).
Routes:
  /api/{dataset}/health|search|similar|layout|tags|tags/index|timeline|images/by_ids|images/filter
  /api/datasets                       list datasets + counts
  /media/{dataset}/...                derivatives (thumb/preview/atlas)
  legacy un-prefixed routes (/search, /layout, /media/...) map to the archive dataset.
One CLIP model instance (same model + preprocessing as the local pipeline) serves all datasets.
Only published images are ever returned; local paths are never included in responses.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import DATASETS, PROJECT, db_url  # noqa: E402
from pipeline.embeddings import ClipEmbedder  # noqa: E402

MODEL_NAME = os.environ.get("CLIP_MODEL", "ViT-L-14")
CACHE_SIZE = int(os.environ.get("TEXT_CACHE_SIZE", 2000))
RATE_LIMIT_PER_MIN = int(os.environ.get("RATE_LIMIT", "120"))   # per client IP, search-type routes
DATASET_ORDER = ["archive", "mood"]


class SearchRequest(BaseModel):
    query: str
    limit: int = 50
    offset: int = 0


class SimilarRequest(BaseModel):
    image_id: str
    limit: int = 20


class Dataset:
    """In-memory search index for one dataset (published images only)."""

    def __init__(self, name: str):
        self.name = name
        cfg = DATASETS[name]
        self.label = cfg["label"]
        self.root: Path = cfg["root"]
        self.layouts = self.root / "layouts"
        self.derivatives = self.root / "derivatives"
        self.db = db_url(name)
        self.ids: list[str] = []
        self.idx: dict[str, int] = {}
        self.emb: Optional[np.ndarray] = None
        self.available = False
        self.cache: dict[str, tuple[float, object]] = {}

    def load(self) -> None:
        try:
            import psycopg2
            conn = psycopg2.connect(self.db)
            cur = conn.cursor()
            cur.execute("""
                SELECT e.image_id, e.embedding::text FROM embeddings e
                JOIN images i ON e.image_id = i.id
                WHERE i.is_published = true ORDER BY e.image_id;
            """)
            rows = cur.fetchall()
            conn.close()
            ids = [r[0] for r in rows]
            emb = np.empty((len(rows), 768), dtype=np.float32)
            for k, (_, v) in enumerate(rows):
                emb[k] = np.fromstring(v.strip("[]"), sep=",", dtype=np.float32)
            self.ids, self.emb = ids, emb
            self.idx = {iid: i for i, iid in enumerate(ids)}
            self.available = len(ids) > 0
            self.cache.clear()
            print(f"[API] {self.name}: {len(ids):,} published embeddings")
        except Exception as e:
            print(f"[API] {self.name}: not available ({e})")
            self.available = False

    def q(self, sql: str, params=()):
        import psycopg2
        conn = psycopg2.connect(self.db)
        try:
            cur = conn.cursor()
            cur.execute(sql, params)
            return cur.fetchall()
        finally:
            conn.close()

    def cached(self, key: str, ttl: float, fn):
        hit = self.cache.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        val = fn()
        self.cache[key] = (time.time(), val)
        return val


DS: dict[str, Dataset] = {n: Dataset(n) for n in DATASET_ORDER if n in DATASETS}
embedder: Optional[ClipEmbedder] = None
load_time = 0.0
_rate: dict[str, deque] = {}
_rate_lock = threading.Lock()

app = FastAPI(title="DT ARCHIVE API", version="0.3.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


@app.on_event("startup")
async def startup():
    global embedder, load_time
    t0 = time.time()
    embedder = ClipEmbedder()
    for d in DS.values():
        d.load()
    load_time = time.time() - t0
    print(f"[API] ready in {load_time:.1f}s")


@lru_cache(maxsize=CACHE_SIZE)
def text_vec(text: str) -> np.ndarray:
    v, _ = embedder.embed_text(text)  # type: ignore[union-attr]
    return np.asarray(v, dtype=np.float32)


def rate_limit(request: Request):
    ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")
    now = time.time()
    with _rate_lock:
        dq = _rate.setdefault(ip, deque())
        while dq and now - dq[0] > 60:
            dq.popleft()
        if len(dq) >= RATE_LIMIT_PER_MIN:
            raise HTTPException(status_code=429, detail="Rate limit exceeded — try again in a minute.")
        dq.append(now)


def get_ds(name: str) -> Dataset:
    d = DS.get(name)
    if not d:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{name}'")
    return d


def need(d: Dataset):
    if not d.available or d.emb is None:
        raise HTTPException(status_code=503, detail=f"Dataset '{d.name}' is still being indexed")


# ─── dataset routes ──────────────────────────────────────────────
r = APIRouter()


@r.get("/health")
async def health(dataset: str):
    d = get_ds(dataset)
    return {"status": "ok", "dataset": d.name, "model": MODEL_NAME, "embeddings_loaded": len(d.ids),
            "embedding_dim": 768, "startup_time_s": round(load_time, 1), "db_available": d.available}


@r.post("/search")
async def search(dataset: str, req: SearchRequest, request: Request):
    rate_limit(request)
    d = get_ds(dataset); need(d)
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    if len(q) > 500:
        raise HTTPException(status_code=400, detail="Query too long (max 500 chars)")
    limit = max(1, min(req.limit, 500))
    sims = d.emb @ text_vec(q)
    k = min(len(sims), req.offset + limit)
    top = np.argpartition(-sims, k - 1)[:k] if k < len(sims) else np.arange(len(sims))
    top = top[np.argsort(-sims[top])][req.offset:req.offset + limit]
    return {"query": q, "results": [{"image_id": d.ids[i], "score": float(sims[i])} for i in top],
            "total": len(d.ids), "limit": limit, "offset": req.offset}


@r.post("/similar")
async def similar(dataset: str, req: SimilarRequest, request: Request):
    rate_limit(request)
    d = get_ds(dataset); need(d)
    i = d.idx.get(req.image_id)
    if i is None:
        raise HTTPException(status_code=404, detail="Image not found")
    sims = d.emb @ d.emb[i]
    sims[i] = -2
    limit = max(1, min(req.limit, 300))
    top = np.argpartition(-sims, limit)[:limit] if limit < len(sims) else np.arange(len(sims))
    top = top[np.argsort(-sims[top])]
    return {"image_id": req.image_id, "results": [{"image_id": d.ids[j], "score": float(sims[j])} for j in top if sims[j] > -2]}


@r.get("/layout")
async def layout(dataset: str, layout_type: str = Query("umap", pattern="^(umap|tsne)$"), dim: int = Query(2, ge=2, le=3)):
    d = get_ds(dataset)
    version = f"{layout_type}-3d-v1" if dim == 3 else f"{layout_type}-v1"

    def build():
        p = d.layouts / f"layout_{version}.json"
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"No {version} layout yet")
        L = json.loads(p.read_text())
        pub = d.idx
        ids, coords, seen = [], [], set()
        for iid, c in zip(L["image_ids"], L["coords"]):
            if iid in pub and iid not in seen:
                seen.add(iid); ids.append(iid); coords.append([round(x, 4) for x in c])
        return {"layout_type": layout_type, "version": version, "image_ids": ids, "coords": coords, "count": len(ids), "dim": dim}
    return d.cached(f"layout:{version}", 300, build)


@r.get("/tags")
async def tags(dataset: str):
    d = get_ds(dataset)
    rows = d.q("""SELECT t->>'category', t->>'value', count(*) FROM images, jsonb_array_elements(suggested_tags) t
                  WHERE is_published GROUP BY 1, 2 ORDER BY 3 DESC""")
    out: dict[str, list] = {}
    for c, v, n in rows:
        out.setdefault(c, []).append({"value": v, "count": n})
    return {"tags": out}


@r.get("/tags/index")
async def tags_index(dataset: str):
    d = get_ds(dataset)

    def build():
        vocab: dict[str, int] = {}
        items: dict[str, list[int]] = {}
        for iid, sug, conf in d.q("SELECT id, suggested_tags, confirmed_tags FROM images WHERE is_published"):
            ix: list[int] = []
            for t in (conf or []) + (sug or []):
                if isinstance(t, dict) and "category" in t and "value" in t:
                    k = vocab.setdefault(f"{t['category']}:{t['value']}", len(vocab))
                    if k not in ix:
                        ix.append(k)
            items[iid] = ix
        return {"vocab": list(vocab), "items": items}
    return d.cached("tags_index", 120, build)


@r.get("/timeline")
async def timeline(dataset: str):
    d = get_ds(dataset)

    def build():
        code = {"filename": "f", "metadata": "m", "file": "d"}
        rows = d.q("""SELECT id, extract(epoch from made_at AT TIME ZONE current_setting('TimeZone'))::bigint, made_at_source
                      FROM images WHERE is_published AND made_at IS NOT NULL""")
        return {"items": {i: [t, code.get(s, "d")] for i, t, s in rows}}
    return d.cached("timeline", 120, build)


@r.post("/images/by_ids")
async def by_ids(dataset: str, image_ids: list[str]):
    d = get_ds(dataset)
    image_ids = image_ids[:500]
    if not image_ids:
        return {"images": {}}
    rows = d.q("""SELECT id, filename, width, height, suggested_caption, suggested_tags, source_prompt,
                         to_char(made_at, 'YYYY-MM-DD"T"HH24:MI:SS'), made_at_source,
                         manual_title, manual_caption, attribution, confirmed_tags
                  FROM images WHERE id = ANY(%s) AND is_published""", (image_ids,))
    return {"images": {r_[0]: {
        "id": r_[0], "filename": r_[1], "width": r_[2], "height": r_[3],
        "suggested_caption": r_[4], "suggested_tags": r_[5], "source_prompt": r_[6] or None,
        "made_at": r_[7], "made_at_source": r_[8], "title": r_[9], "caption": r_[10],
        "attribution": r_[11], "confirmed_tags": r_[12],
    } for r_ in rows}}


@r.post("/images/filter")
async def images_filter(dataset: str, tags_: list[str]):
    d = get_ds(dataset)
    conds, params = [], []
    for t in tags_[:20]:
        if ":" in t:
            c, v = t.split(":", 1)
            conds.append("EXISTS (SELECT 1 FROM jsonb_array_elements(suggested_tags) x WHERE x->>'category'=%s AND x->>'value'=%s)")
            params += [c, v]
    where = (" AND " + " AND ".join(conds)) if conds else ""
    ids = [x[0] for x in d.q(f"SELECT id FROM images WHERE is_published{where}", params)]
    return {"image_ids": ids, "count": len(ids)}


@r.get("/download/{image_id}")
async def download_image(dataset: str, image_id: str):
    """Published image as an attachment (800px preview; metadata stripped). Never the original file."""
    d = get_ds(dataset)
    if image_id not in d.idx or not all(c in "0123456789abcdef" for c in image_id):
        raise HTTPException(status_code=404, detail="Image not found")
    p = d.derivatives / image_id[:2] / f"{image_id}_preview.jpg"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(p, media_type="image/jpeg", filename=f"dt-archive-{dataset}-{image_id}.jpg",
                        headers={"Cache-Control": "public, max-age=86400"})


app.include_router(r, prefix="/api/{dataset}")

# ─── dataset ZIP downloads (built by scripts/build_downloads.py) ──
_DL = PROJECT / "downloads"


@app.get("/api/downloads")
async def downloads_index():
    p = _DL / "index.json"
    return JSONResponse(json.loads(p.read_text()) if p.exists() else {})


@app.get("/downloads/{name}")
async def download_zip(name: str):
    allowed = {"dt-archive-ai.zip", "dt-archive-mood.zip", "dt-archive-all.zip"}
    p = _DL / name
    if name not in allowed or not p.exists():
        raise HTTPException(status_code=404, detail="Not available yet")
    return FileResponse(p, media_type="application/zip", filename=name)


@app.get("/api/datasets")
async def datasets():
    return {"datasets": [{"id": n, "label": d.label, "count": len(d.ids), "available": d.available} for n, d in DS.items()]}


# ─── legacy un-prefixed routes → archive (keeps old links/clients working) ──
@app.middleware("http")
async def legacy_dataset(request: Request, call_next):
    p = request.url.path
    if p in {"/health", "/search", "/similar", "/layout", "/tags", "/tags/index", "/timeline", "/images/by_ids", "/images/filter"}:
        request.scope["path"] = "/api/archive" + p
    elif p.startswith("/media/") and not p.startswith(tuple(f"/media/{n}/" for n in DS)):
        request.scope["path"] = "/media/archive/" + p[len("/media/"):]
    resp = await call_next(request)
    if request.scope["path"].startswith("/media/"):
        resp.headers.setdefault("Cache-Control", "public, max-age=86400")
    return resp


# ─── media per dataset ──────────────────────────────────────────
for n, d in DS.items():
    d.derivatives.mkdir(parents=True, exist_ok=True)
    app.mount(f"/media/{n}", StaticFiles(directory=str(d.derivatives)), name=f"media-{n}")

# ─── built site (same origin), mounted last ─────────────────────
_SITE = PROJECT / "frontend" / "dist"
if _SITE.exists():
    app.mount("/", StaticFiles(directory=str(_SITE), html=True), name="site")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
