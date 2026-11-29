#!/usr/bin/env bash
# Upload public media + downloads to R2 (bucket dt-archive-media). Resumable: re-run to continue.
# Layout:  media/archive/<xx>/<id>_{thumb,preview}.jpg, media/archive/atlas/*   (same for mood)
#          downloads/dt-archive-{ai,mood,all}.zip
# Only *_thumb.jpg / *_preview.jpg and atlas sheets are uploaded (no AVIF/originals; hidden images
# were already moved out of derivatives/ by hide_content.py). One 1Password prompt per run.
set -euo pipefail
cd "$(dirname "$0")/.."
eval "$(scripts/r2.sh --env)"
FLAGS=(--transfers 48 --checkers 64 --size-only --s3-no-check-bucket --stats 30s --stats-one-line --log-level NOTICE)
rclone copy derivatives r2:dt-archive-media/media/archive --include "*_thumb.jpg" --include "*_preview.jpg" --include "atlas/**" "${FLAGS[@]}"
echo "ARCHIVE MEDIA DONE"
rclone copy datasets/mood/derivatives r2:dt-archive-media/media/mood --include "*_thumb.jpg" --include "*_preview.jpg" --include "atlas/**" "${FLAGS[@]}"
echo "MOOD MEDIA DONE"
rclone copy downloads r2:dt-archive-media/downloads --include "*.zip" --s3-chunk-size 64M --s3-upload-concurrency 8 "${FLAGS[@]}"
echo "UPLOAD DONE"
