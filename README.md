# Visual Atlas

A publicly hosted, searchable visual atlas for the Dylan AI Art collection (~21,500 images).

## Quick Start

```bash
# Install dependencies
uv sync

# Inspect the collection
./scripts/atlas.sh inspect

# Run the 200-image pilot
./scripts/atlas.sh pilot

# Full indexing (~47 min on M4 Pro)
./scripts/atlas.sh index

# Build map layouts
./scripts/atlas.sh layouts

# Local preview
./scripts/atlas.sh preview

# Deploy
./scripts/atlas.sh deploy
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  LOCAL (Mac Mini M4 Pro)                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │ Scan          │  │ Derivatives  │  │ CLIP ViT-L-14 │      │
│  │ (scan.py)     │→ │ (thumbs,     │  │ Embeddings   │      │
│  │               │  │  previews,   │  │ (MPS)        │      │
│  │               │  │  AVIF)       │  │              │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
│                          │                    │              │
│                    ┌─────▼──────────────────▼─────┐         │
│                    │ Checkpoint (JSON)              │         │
│                    │ index_state.json                │         │
│                    └────────────────┬───────────────┘         │
│                                     │                          │
│                    ┌────────────────▼───────────────┐         │
│                    │ UMAP / t-SNE Layout Builder     │         │
│                    └────────────────────────────────┘         │
└─────────────────────────────────────────────────────────────┘
                                      │ sync
                    ┌─────────────────▼───────────────┐
│  CLOUD (Cloudflare + Supabase)                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │ Cloudflare R2 │  │ CF Pages     │  │ Supabase     │      │
│  │ (derivatives) │  │ (React app)  │  │ (Postgres +  │      │
│  │               │  │              │  │  pgvector)   │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
│                                       │                      │
│                              ┌────────▼────────┐             │
│                              │ Python API      │             │
│                              │ (containerized)  │             │
│                              │ CLIP text enc.   │             │
│                              └──────────────────┘             │
└─────────────────────────────────────────────────────────────┘
```

## Configuration

Copy `.env.example` to `.env` and fill in:

- **SUPABASE_URL** / **SUPABASE_ANON_KEY** / **SUPABASE_SERVICE_ROLE_KEY** — from Supabase dashboard
- **R2_ACCOUNT_ID** / **R2_ACCESS_KEY_ID** / **R2_SECRET_ACCESS_KEY** — from Cloudflare dashboard
- **VITE_API_BASE** — URL where the Python API is hosted
- **VITE_DERIVATIVES_BASE** — R2 public URL or local derivative server

## Indexing

The pipeline never modifies, moves, or deletes original images. It:

1. **Scans** the source directory for image files
2. **Hashes** each file (SHA-256) for deduplication and stable IDs
3. **Generates derivatives**: 200px thumbnails, 800px previews, AVIF full-size
4. **Extracts CLIP embeddings** (768-dim, ViT-L-14, normalized)
5. **Parses** accompanying SD settings .txt files for original prompts
6. **Builds UMAP + t-SNE** 2D map layouts

State is checkpointed every 50 images in `checkpoints/index_state.json`. The pipeline is resumable — just run `./scripts/atlas.sh index` again.

## Model Configuration

- **Model**: OpenAI CLIP ViT-L-14 (via open_clip)
- **Pretrained weights**: `openai`
- **Embedding dimension**: 768
- **Image size**: 224×224
- **Normalization**: mean=[0.4815, 0.4578, 0.4082], std=[0.2686, 0.2613, 0.2758]
- **Device**: MPS (Metal Performance Shaders) on Apple Silicon

The hosted text encoder uses the same model + preprocessing. Never substitute an unrelated text embedding API.

## Search

- **Natural-language text search** — POST `/search` with query text
- **More like this** — POST `/similar` with image_id
- **Tag/metadata filters** — via Supabase RLS + query parameters
- **Combined semantic + keyword** — Supabase full-text on captions/titles + pgvector similarity

Full-dimensional embeddings (768-dim) are used for similarity search, never 2D map coordinates.

## Map Layouts

- **UMAP** (default): n_neighbors=15, min_dist=0.1, metric=cosine
- **t-SNE** (alternative): perplexity=30, metric=cosine, init=pca
- Layouts are **versioned** (`umap-v1`, `tsne-v1`) to avoid rearranging during browsing
- New images are mapped to the existing layout using transform-only UMAP (no refit)
- Full layout rebuild is needed when: model changes, or >20% of images are new

## Publication

- `is_published` flag on each image in Supabase
- Anonymous visitors can only read published images (RLS policy)
- Originals are never exposed — only derivatives (thumbnails, previews, AVIF)
- Local file paths are kept out of public API responses
- GPS and unnecessary EXIF are stripped from all public derivatives

## Security

- All admin credentials and service-role keys are server-side only
- RLS policies ensure anonymous visitors can only read published data
- Derivatives are uploaded directly to R2 — not routed through serverless functions
- Rate limiting on the API (60 req/min default)

## Hosting Costs (Estimated from Pilot)

| Service | Free Tier | Production |
|---------|-----------|------------|
| Cloudflare R2 | 10 GB free | $0 (3.8 GB fits) |
| Cloudflare Pages | Unlimited | $0 |
| Supabase | 500 MB DB | $25/mo (Pro) |
| API container (Fly.io) | $3/mo min | ~$5/mo |
| **Total** | **$3-5/mo** | **~$30/mo** |

## Maintenance

```bash
# Check indexing status
./scripts/atlas.sh status

# Add new images (re-run index — it's incremental)
./scripts/atlas.sh index

# Rebuild layouts after adding images
./scripts/atlas.sh layouts

# Sync to production
./scripts/atlas.sh sync --dry-run  # preview
./scripts/atlas.sh sync             # upload

# Deploy frontend
./scripts/atlas.sh deploy
```

## Backup / Export

```bash
# Export database
pg_dump $DATABASE_URL > backups/db_$(date +%Y%m%d).sql

# Export embeddings
cp checkpoints/index_state.json backups/index_$(date +%Y%m%d).json

# Export layouts
cp layouts/*.json backups/
```
