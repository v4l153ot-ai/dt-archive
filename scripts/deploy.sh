#!/usr/bin/env bash
# DT ARCHIVE — one-command deploy to Cloudflare (+ Fly.io search). Run from anywhere.
#
#   scripts/deploy.sh            # data + media + site (incremental; safe to re-run)
#   scripts/deploy.sh site       # just rebuild + redeploy the website/Worker
#   scripts/deploy.sh search     # just redeploy the Fly.io text-search service
#   scripts/deploy.sh data       # re-export + upload maps/tags/meta/similar (after refresh / hide)
#
# Needs: wrangler (logged in), flyctl (logged in), rclone, 1Password CLI (R2 key in VALIS "API Credential").
# Live: https://site.dt-archive.workers.dev  ·  search: https://dt-archive-search.fly.dev
set -euo pipefail
cd "$(dirname "$0")/.."
what="${1:-all}"

data() {
  echo "▶ export published data"
  .venv/bin/python scripts/export_cloud.py
  echo "▶ upload data + media to R2 (one 1Password prompt)"
  eval "$(scripts/r2.sh --env)"
  F=(--transfers 48 --checkers 64 --size-only --s3-no-check-bucket --log-level NOTICE)
  rclone sync cloudflare/static r2:dt-archive-media/static "${F[@]}"
  rclone sync derivatives r2:dt-archive-media/media/archive --include "*_thumb.jpg" --include "*_preview.jpg" --include "atlas/**" "${F[@]}"
  rclone sync datasets/mood/derivatives r2:dt-archive-media/media/mood --include "*_thumb.jpg" --include "*_preview.jpg" --include "atlas/**" "${F[@]}"
  rclone copy downloads r2:dt-archive-media/downloads --include "*.zip" --s3-chunk-size 64M "${F[@]}"
}
# `sync` deletes R2 objects that no longer exist locally → unpublished/hidden images disappear publicly.

site() {
  echo "▶ build site"
  (cd frontend && node_modules/.bin/vite build)
  echo "▶ deploy Worker"
  (cd cloudflare/worker && wrangler deploy)
}

search() {
  echo "▶ deploy search (Fly.io)"
  (cd cloudflare/search && flyctl deploy --remote-only --ha=false --wait-timeout 10m)
}

case "$what" in
  all)    data; site; [ cloudflare/search/bundle/archive_emb.f16 -nt cloudflare/search/.deployed ] 2>/dev/null && { search; touch cloudflare/search/.deployed; } || true ;;
  data)   data ;;
  site)   site ;;
  search) search; touch cloudflare/search/.deployed ;;
  *) echo "usage: $0 [all|data|site|search]"; exit 1 ;;
esac
echo "▶ verify"
.venv/bin/python scripts/check_live.py https://site.dt-archive.workers.dev || true
