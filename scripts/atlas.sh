#!/usr/bin/env bash
# Visual Atlas — Unified CLI
# All commands for inspecting, indexing, syncing, and deploying.

set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

PYTHON=".venv/bin/python"
SCRIPTS="$PROJECT_DIR/scripts"
# Collection: archive (DYLAN AI ART, default) or mood (RESEARCH). e.g. ./scripts/atlas.sh --set mood refresh
if [[ "${1:-}" == "--set" ]]; then export ATLAS_DATASET="$2"; shift 2; fi
export ATLAS_DATASET="${ATLAS_DATASET:-archive}"

usage() {
    cat <<EOF
Visual Atlas — Commands

  inspect          Scan source folder, count images by format, report sizes
  pilot            Run 200-image pilot with full measurements
  index             Full indexing pipeline (resumable with checkpoints)
  index --restart   Restart indexing from scratch
  refresh           Sync with source folder (removes deleted, adds new/changed) and rebuild everything
                    add "--set mood" first to work on the Mood collection, e.g.  ./scripts/atlas.sh --set mood refresh
  layouts           Rebuild UMAP + t-SNE map layouts from embeddings
  atlas              Rebuild image sprite sheets (run after index/layouts)
  load-db            Load indexed data into PostgreSQL
  tag                Generate suggested tags + captions for all images
  sync --dry-run    Show what would be synced to R2 + Supabase
  sync              Upload derivatives to R2, sync metadata to Supabase
  add-folder <path>  Add a new source folder to the index
  preview           Start local preview server (API + derivative server)
  deploy             Deploy frontend to Cloudflare Pages
  status             Show indexing status and stats

Examples:
  ./scripts/atlas.sh inspect
  ./scripts/atlas.sh pilot
  ./scripts/atlas.sh index
  ./scripts/atlas.sh layouts
  ./scripts/atlas.sh sync --dry-run
  ./scripts/atlas.sh preview
EOF
}

case "${1:-}" in
    inspect)
        echo "=== Inspecting collection ==="
        $PYTHON -c "
import sys; sys.path.insert(0, '$PROJECT_DIR')
from pipeline.scan import scan_directory, format_breakdown
import json, os
records = scan_directory(os.path.expanduser('~/Documents/DYLAN AI ART'), include_exif=False, compute_hashes=False)
stats = format_breakdown(records)
print(f'Total images: {len(records)}')
print(f'Formats:')
for fmt, info in sorted(stats.items(), key=lambda x: -x[1]['count']):
    print(f'  {fmt:8s}: {info[\"count\"]:6d} files, {info[\"total_bytes\"]/1e9:.2f} GB')
total = sum(r.file_size_bytes for r in records)
print(f'Total size: {total/1e9:.1f} GB')
print(f'Subdirectories: {len(set(os.path.dirname(r.relative_path) for r in records))}')
"
        ;;

    pilot)
        echo "=== Running 200-image pilot ==="
        $PYTHON scripts/pilot.py
        ;;

    index)
        shift
        if [[ "${1:-}" == "--restart" ]]; then
            $PYTHON scripts/index_full.py --restart
        else
            $PYTHON scripts/index_full.py
        fi
        ;;

    layouts)
        echo "=== Building map layouts ==="
        $PYTHON scripts/build_layouts.py
        ;;

    sync-source)
        $PYTHON scripts/sync_source.py
        ;;

    refresh)
        echo "=== [$ATLAS_DATASET] Refreshing from source folder (deletions, edits, new files) ==="
        if [[ "$ATLAS_DATASET" == "archive" ]]; then $PYTHON scripts/sync_source.py; else $PYTHON scripts/index_dataset.py; fi
        $PYTHON scripts/build_layouts.py
        $PYTHON scripts/build_layouts_3d.py
        $PYTHON scripts/build_atlas.py
        $PYTHON -m pipeline.tagging
        $PYTHON scripts/load_db.py
        $PYTHON scripts/update_tags.py
        $PYTHON scripts/extract_dates.py
        echo "Done. Restart the API (or ./scripts/atlas.sh preview) to serve the new index."
        ;;

    dates)
        $PYTHON scripts/extract_dates.py
        ;;

    atlas)
        echo "=== Building image sprite sheets ==="
        $PYTHON scripts/build_atlas.py
        ;;

    load-db)
        shift
        if [[ "${1:-}" == "--dry-run" ]]; then
            $PYTHON scripts/load_db.py --dry-run
        else
            $PYTHON scripts/load_db.py
        fi
        ;;

    tag)
        echo "=== Tagging all images ==="
        $PYTHON -m pipeline.tagging
        ;;

    update-tags)
        echo "=== Updating suggested tags in database ==="
        $PYTHON scripts/update_tags.py
        ;;

    sync)
        shift
        if [[ "${1:-}" == "--dry-run" ]]; then
            $PYTHON scripts/sync.py --dry-run
        else
            $PYTHON scripts/sync.py
        fi
        ;;

    add-folder)
        if [[ -z "${2:-}" ]]; then
            echo "Usage: atlas.sh add-folder <path>"
            exit 1
        fi
        echo "Adding folder: $2"
        # TODO: implement multi-folder indexing
        echo "Not yet implemented. Use 'index --restart' with the new folder in SOURCE_DIR."
        ;;

    preview)
        echo "=== Starting local preview ==="
        bash scripts/start_preview.sh
        ;;

    deploy)
        echo "=== Deploying to Cloudflare Pages ==="
        cd frontend
        npx vite build
        npx wrangler pages deploy dist --project-name=visual-atlas
        ;;

    status)
        echo "=== Indexing Status ==="
        if [[ -f "$PROJECT_DIR/checkpoints/index_state.json" ]]; then
            $PYTHON -c "
import json
with open('$PROJECT_DIR/checkpoints/index_state.json') as f:
    state = json.load(f)
print(f'Run ID: {state.get(\"run_id\", \"N/A\")}')
print(f'Status: {state.get(\"status\", \"N/A\")}')
print(f'Total files: {state.get(\"total_files\", 0)}')
print(f'Processed: {len(state.get(\"processed\", []))}')
print(f'Failed: {len(state.get(\"failed\", []))}')
print(f'Started: {state.get(\"started_at\", \"N/A\")}')
print(f'Completed: {state.get(\"completed_at\", \"N/A\")}')
if state.get('model_config'):
    mc = state['model_config']
    print(f'Model: {mc.get(\"model_name\", \"?\")} ({mc.get(\"pretrained\", \"?\")})')
    print(f'Embedding dim: {mc.get(\"embedding_dim\", \"?\")}')
"
        else
            echo "No indexing state found. Run 'atlas.sh index' first."
        fi
        ;;

    *)
        usage
        exit 1
        ;;
esac
