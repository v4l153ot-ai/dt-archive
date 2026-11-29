/**
 * DT ARCHIVE — Cloudflare Worker (site + API + media), no Mac required.
 *
 *   /                         built React site (Workers static assets, ./dist)
 *   /api/{set}/search         → proxied to the Fly.io CLIP text-search service (same model as indexing)
 *   /api/{set}/similar        precomputed top-24 full-dimensional cosine neighbours (R2 JSON)
 *   /api/{set}/layout|tags|tags/index|timeline|images/by_ids|images/filter|health|download/{id}
 *   /api/datasets, /api/downloads
 *   /media/{set}/...          thumbnails, previews, atlas sheets (R2, long cache)
 *   /downloads/{zip}          dataset ZIPs (R2, range requests supported)
 *
 * Only published images exist in R2 (export_cloud.py + upload_r2.sh); hidden ids never get uploaded.
 */
export interface Env {
  MEDIA: R2Bucket;
  ASSETS: Fetcher;
  SEARCH_ORIGIN: string; // https://dt-archive-search.fly.dev
}

const SETS = new Set(["archive", "mood"]);
const ZIPS = new Set(["dt-archive-ai.zip", "dt-archive-mood.zip", "dt-archive-all.zip"]);
const ID_RE = /^[0-9a-f]{16}$/;
const JSON_H = { "content-type": "application/json; charset=utf-8", "access-control-allow-origin": "*" };

const json = (body: unknown, status = 200, extra: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), { status, headers: { ...JSON_H, ...extra } });
const err = (status: number, detail: string) => json({ detail }, status);

// in-isolate cache of parsed JSON shards (warm requests skip R2)
const cache = new Map<string, unknown>();
async function r2json<T = any>(env: Env, key: string): Promise<T | null> {
  if (cache.has(key)) return cache.get(key) as T;
  const obj = await env.MEDIA.get(key);
  if (!obj) return null;
  const v = (await obj.json()) as T;
  if (cache.size > 300) cache.clear();
  cache.set(key, v);
  return v;
}

async function serveR2(env: Env, key: string, req: Request, opts: { cache?: string; download?: string; type?: string } = {}) {
  const range = req.headers.get("range");
  const obj = await env.MEDIA.get(key, range ? { range: req.headers } : {});
  if (!obj) return err(404, "Not found");
  const h = new Headers();
  obj.writeHttpMetadata(h);
  h.set("etag", obj.httpEtag);
  h.set("cache-control", opts.cache ?? "public, max-age=31536000, immutable");
  h.set("access-control-allow-origin", "*");
  h.set("accept-ranges", "bytes");
  if (opts.type) h.set("content-type", opts.type);
  if (opts.download) h.set("content-disposition", `attachment; filename="${opts.download}"`);
  if (range && obj.range && "offset" in obj.range) {
    const off = obj.range.offset ?? 0;
    const len = obj.range.length ?? obj.size - off;
    h.set("content-range", `bytes ${off}-${off + len - 1}/${obj.size}`);
    h.set("content-length", String(len));
    return new Response(obj.body, { status: 206, headers: h });
  }
  h.set("content-length", String(obj.size));
  return new Response(req.method === "HEAD" ? null : obj.body, { headers: h });
}

async function api(env: Env, req: Request, set: string, rest: string, url: URL): Promise<Response> {
  if (!SETS.has(set)) return err(404, `Unknown dataset '${set}'`);
  const base = `static/${set}`;

  if (rest === "search" && req.method === "POST") {
    const body = await req.text();
    if (body.length > 2000) return err(400, "Query too long (max 500 chars)");
    const r = await fetch(`${env.SEARCH_ORIGIN}/api/${set}/search`, {
      method: "POST",
      headers: { "content-type": "application/json", "cf-connecting-ip": req.headers.get("cf-connecting-ip") ?? "" },
      body,
    });
    return new Response(r.body, { status: r.status, headers: JSON_H });
  }

  if (rest === "similar" && req.method === "POST") {
    const { image_id, limit = 20 } = (await req.json().catch(() => ({}))) as { image_id?: string; limit?: number };
    if (!image_id || !ID_RE.test(image_id)) return err(404, "Image not found");
    const shard = await r2json<Record<string, [string, number][]>>(env, `${base}/similar/${image_id.slice(0, 2)}.json`);
    const hits = shard?.[image_id];
    if (!hits) return err(404, "Image not found");
    const n = Math.max(1, Math.min(Number(limit) || 20, hits.length));
    return json({ image_id, results: hits.slice(0, n).map(([id, score]) => ({ image_id: id, score })) });
  }

  if (rest === "layout") {
    const lt = url.searchParams.get("layout_type") === "tsne" ? "tsne" : "umap";
    const dim = url.searchParams.get("dim") === "3" ? 3 : 2;
    return serveR2(env, `${base}/layout_${lt}_${dim}.json`, req, { cache: "public, max-age=600", type: JSON_H["content-type"] });
  }
  if (rest === "tags") return serveR2(env, `${base}/tags.json`, req, { cache: "public, max-age=600", type: JSON_H["content-type"] });
  if (rest === "tags/index") return serveR2(env, `${base}/tags_index.json`, req, { cache: "public, max-age=600", type: JSON_H["content-type"] });
  if (rest === "timeline") return serveR2(env, `${base}/timeline.json`, req, { cache: "public, max-age=600", type: JSON_H["content-type"] });

  if (rest === "images/by_ids" && req.method === "POST") {
    const ids = ((await req.json().catch(() => [])) as string[]).filter((i) => typeof i === "string" && ID_RE.test(i)).slice(0, 500);
    const out: Record<string, unknown> = {};
    const byShard = new Map<string, string[]>();
    for (const id of ids) byShard.set(id.slice(0, 2), [...(byShard.get(id.slice(0, 2)) ?? []), id]);
    await Promise.all([...byShard].map(async ([pre, list]) => {
      const shard = await r2json<Record<string, unknown>>(env, `${base}/meta/${pre}.json`);
      for (const id of list) if (shard?.[id]) out[id] = shard[id];
    }));
    return json({ images: out });
  }

  if (rest === "images/filter" && req.method === "POST") {
    const tags = ((await req.json().catch(() => [])) as string[]).slice(0, 20);
    const idx = await r2json<{ vocab: string[]; items: Record<string, number[]> }>(env, `${base}/tags_index.json`);
    if (!idx) return err(503, "Index unavailable");
    const want = tags.map((t) => idx.vocab.indexOf(t)).filter((k) => k >= 0);
    const ids = Object.entries(idx.items).filter(([, ks]) => want.every((k) => ks.includes(k))).map(([id]) => id);
    return json({ image_ids: ids, count: ids.length });
  }

  if (rest.startsWith("download/")) {
    const id = rest.slice(9);
    if (!ID_RE.test(id)) return err(404, "Image not found");
    return serveR2(env, `media/${set}/${id.slice(0, 2)}/${id}_preview.jpg`, req, {
      download: `dt-archive-${set}-${id}.jpg`, type: "image/jpeg", cache: "public, max-age=86400",
    });
  }

  if (rest === "health") {
    const ds = await r2json<{ datasets: { id: string; count: number }[] }>(env, "static/datasets.json");
    const n = ds?.datasets.find((d) => d.id === set)?.count ?? 0;
    return json({ status: "ok", dataset: set, model: "ViT-L-14", embeddings_loaded: n, embedding_dim: 768, db_available: n > 0 });
  }
  return err(404, "Not found");
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    const p = url.pathname;
    if (req.method === "OPTIONS") {
      return new Response(null, { headers: { ...JSON_H, "access-control-allow-methods": "GET,POST,HEAD", "access-control-allow-headers": "content-type,range" } });
    }
    try {
      if (p === "/api/datasets") return serveR2(env, "static/datasets.json", req, { cache: "public, max-age=300", type: JSON_H["content-type"] });
      if (p === "/api/downloads") return serveR2(env, "static/downloads.json", req, { cache: "public, max-age=300", type: JSON_H["content-type"] });
      let m = p.match(/^\/api\/([a-z]+)\/(.+)$/);
      if (m) return await api(env, req, m[1], m[2], url);
      m = p.match(/^\/media\/([a-z]+)\/(atlas\/[\w.-]+|[0-9a-f]{2}\/[0-9a-f]{16}_(?:thumb|preview)\.jpg)$/);
      if (m) return SETS.has(m[1]) ? serveR2(env, `media/${m[1]}/${m[2]}`, req, m[2].endsWith(".json") ? { cache: "public, max-age=3600" } : {}) : err(404, "Not found");
      if (p.startsWith("/media/")) return err(404, "Not found");
      m = p.match(/^\/downloads\/([\w.-]+)$/);
      if (m) return ZIPS.has(m[1]) ? serveR2(env, `downloads/${m[1]}`, req, { download: m[1], type: "application/zip", cache: "public, max-age=86400" }) : err(404, "Not available");
      if (p.startsWith("/api/") || p.startsWith("/downloads/")) return err(404, "Not found");
      return env.ASSETS.fetch(req);
    } catch (e) {
      return err(500, "Server error");
    }
  },
};
