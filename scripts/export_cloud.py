#!/usr/bin/env python3
"""
Export everything the hosted site needs, from the local index (published images only):

  cloudflare/search/bundle/{set}_emb.f16   N×768 float16 L2-normalised CLIP image embeddings
  cloudflare/search/bundle/{set}_ids.json  matching image ids
  cloudflare/static/{set}/...              static JSON the site reads directly from R2:
      layout_{umap|tsne}_{2|3}.json, tags.json, tags_index.json, timeline.json,
      meta/{xx}.json (per-image public metadata sharded by id prefix), similar/{xx}.json
  cloudflare/static/datasets.json, downloads.json

No local paths, EXIF, or unpublished images are ever exported.
  .venv/bin/python scripts/export_cloud.py
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.config import DATASETS, PROJECT, db_url  # noqa: E402

BUNDLE = PROJECT / "cloudflare" / "search" / "bundle"
STATIC = PROJECT / "cloudflare" / "static"
SIMILAR_K = 24


def q(name, sql, params=()):
    import psycopg2
    conn = psycopg2.connect(db_url(name))
    cur = conn.cursor()
    cur.execute(sql, params)
    rows = cur.fetchall()
    conn.close()
    return rows


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")))


def export(name: str) -> int:
    t0 = time.time()
    root = DATASETS[name]["root"]
    out = STATIC / name
    rows = q(name, """SELECT e.image_id, e.embedding::text FROM embeddings e JOIN images i ON i.id = e.image_id
                      WHERE i.is_published ORDER BY e.image_id""")
    ids = [r[0] for r in rows]
    pub = set(ids)
    X = np.stack([np.fromstring(r[1].strip("[]"), sep=",", dtype=np.float32) for r in rows])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    BUNDLE.mkdir(parents=True, exist_ok=True)
    X.astype(np.float16).tofile(BUNDLE / f"{name}_emb.f16")
    dump(BUNDLE / f"{name}_ids.json", ids)

    # precomputed "more like this" (full-dimensional cosine, top-K)
    sim = defaultdict(dict)
    for s in range(0, len(ids), 2048):
        S = X[s:s + 2048] @ X.T
        for k in range(S.shape[0]):
            S[k, s + k] = -2
        top = np.argpartition(-S, SIMILAR_K, axis=1)[:, :SIMILAR_K]
        for k in range(S.shape[0]):
            t = top[k][np.argsort(-S[k, top[k]])]
            iid = ids[s + k]
            sim[iid[:2]][iid] = [[ids[j], round(float(S[k, j]), 3)] for j in t]
    for pre, d in sim.items():
        dump(out / "similar" / f"{pre}.json", d)

    # layouts (published only, deduped)
    for lt in ("umap", "tsne"):
        for dim in (2, 3):
            ver = f"{lt}-3d-v1" if dim == 3 else f"{lt}-v1"
            p = root / "layouts" / f"layout_{ver}.json"
            if not p.exists():
                continue
            L = json.loads(p.read_text())
            li, lc, seen = [], [], set()
            for iid, c in zip(L["image_ids"], L["coords"]):
                if iid in pub and iid not in seen:
                    seen.add(iid); li.append(iid); lc.append([round(x, 4) for x in c])
            dump(out / f"layout_{lt}_{dim}.json", {"layout_type": lt, "version": ver, "image_ids": li, "coords": lc, "count": len(li), "dim": dim})

    meta_rows = q(name, """SELECT id, filename, width, height, suggested_caption, suggested_tags, source_prompt,
                                  to_char(made_at, 'YYYY-MM-DD"T"HH24:MI:SS'), made_at_source,
                                  manual_title, manual_caption, attribution, confirmed_tags,
                                  extract(epoch from made_at AT TIME ZONE current_setting('TimeZone'))::bigint
                           FROM images WHERE is_published""")
    meta = defaultdict(dict)
    tags_count = defaultdict(lambda: defaultdict(int))
    vocab, items, timeline = {}, {}, {}
    code = {"filename": "f", "metadata": "m", "file": "d"}
    for r in meta_rows:
        iid = r[0]
        meta[iid[:2]][iid] = {"id": iid, "filename": r[1], "width": r[2], "height": r[3], "suggested_caption": r[4],
                              "suggested_tags": r[5], "source_prompt": r[6] or None, "made_at": r[7], "made_at_source": r[8],
                              "title": r[9], "caption": r[10], "attribution": r[11], "confirmed_tags": r[12]}
        ix = []
        for t in (r[12] or []) + (r[5] or []):
            if isinstance(t, dict) and "category" in t and "value" in t:
                k = vocab.setdefault(f"{t['category']}:{t['value']}", len(vocab))
                if k not in ix:
                    ix.append(k)
        items[iid] = ix
        for t in (r[5] or []):
            if isinstance(t, dict) and "category" in t:
                tags_count[t["category"]][t["value"]] += 1
        if r[13] is not None:
            timeline[iid] = [int(r[13]), code.get(r[8], "d")]
    for pre, d in meta.items():
        dump(out / "meta" / f"{pre}.json", d)
    dump(out / "tags_index.json", {"vocab": list(vocab), "items": items})
    dump(out / "tags.json", {"tags": {c: sorted([{"value": v, "count": n} for v, n in vals.items()], key=lambda x: -x["count"])
                                       for c, vals in tags_count.items()}})
    dump(out / "timeline.json", {"items": timeline})
    print(f"[{name}] {len(ids):,} published · {time.time() - t0:.0f}s")
    return len(ids)


def main():
    counts = {n: export(n) for n in ("archive", "mood")}
    dump(STATIC / "datasets.json", {"datasets": [{"id": n, "label": DATASETS[n]["label"], "count": c, "available": True} for n, c in counts.items()]})
    dl = PROJECT / "downloads" / "index.json"
    if dl.exists():
        (STATIC / "downloads.json").write_text(dl.read_text())


if __name__ == "__main__":
    main()
