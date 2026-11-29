# Visual Atlas — Hosting Plan & Cost Estimate

## Measured Data (from 200-image pilot on M4 Pro)

| Metric | Value |
|--------|-------|
| Total images | 21,459 |
| Original size | 36 GB |
| Derivative size (thumb+preview+AVIF) | 3.8 GB (4% compression) |
| Embeddings storage | 66 MB (21K × 768 × 4 bytes) |
| Full indexing time | ~47 min |
| CLIP model | ViT-L-14 (openai), 768-dim |
| API memory (model + embeddings) | ~1.5 GB RSS |
| Text search latency | ~10ms (warm) |
| Image search latency | ~1ms |

## Architecture

1. **Cloudflare R2** — stores public image derivatives (3.8 GB)
2. **Cloudflare Pages** — hosts React frontend (static)
3. **Supabase** — Postgres + pgvector for metadata, embeddings, auth
4. **Fly.io** — containerized Python API for CLIP text encoding + search

## Cost Breakdown

### Free Tier (Development / Preview)

| Service | Cost | Notes |
|---------|------|-------|
| Cloudflare R2 | $0 | 10 GB free, we need 3.8 GB |
| Cloudflare Pages | $0 | Unlimited static hosting |
| Supabase Free | $0 | 500 MB DB, 2 GB bandwidth, pauses after 7 days |
| Fly.io free | $0 | $3.25/mo credit, enough for small VM |
| **Total** | **$0/mo** | Good for testing |

### Production

| Service | Cost | Notes |
|---------|------|-------|
| Cloudflare R2 | $0 | 3.8 GB < 10 GB free tier |
| Cloudflare Pages | $0 | Free unlimited |
| Supabase Pro | $25/mo | 8 GB DB, no pausing, daily backups |
| Fly.io (shared-cpu-1x, 2GB) | ~$5/mo | Auto-stop/start, 256MB-2GB RAM |
| Custom domain | $0 | Use existing or Cloudflare subdomain |
| **Total** | **~$30/mo** | |

## What You Need To Provide

1. **Cloudflare account** — Run `npx wrangler login` in terminal. I need:
   - Account ID (shown in Cloudflare dashboard)
   - R2 bucket creation permission
   
2. **Supabase account** — Create a project at supabase.com. I need:
   - Project URL
   - Anon public key
   - Service role key (server-side only)

3. **Fly.io account** — Sign up at fly.io. I need:
   - `flyctl` CLI installed: `brew install flyctl`
   - `flyctl auth login`

4. **Custom domain** (optional) — Or use `visual-atlas.pages.dev`

## Deployment Steps

1. `./scripts/atlas.sh load-db` — Load indexed data into PostgreSQL
2. `./scripts/atlas.sh sync` — Upload derivatives to R2
3. `fly deploy` — Deploy API to Fly.io
4. `./scripts/atlas.sh deploy` — Deploy frontend to Cloudflare Pages
5. Set DNS to point custom domain at Cloudflare Pages

## Bandwidth Estimate

- Each thumbnail: ~9 KB, preview: ~96 KB, AVIF: ~71 KB
- A browsing session loads ~50 thumbnails + 5 previews = ~500 KB
- At 1,000 visitors/month × 10 page views = 10,000 sessions = ~5 GB bandwidth
- R2 egress: $0 (free tier includes egress), Supabase: within 250 GB/mo Pro tier
