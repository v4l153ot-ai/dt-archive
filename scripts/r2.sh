#!/usr/bin/env bash
# Run rclone against Cloudflare R2 with credentials pulled live from 1Password (never stored on disk).
#   scripts/r2.sh lsf r2:dt-archive-media
#   scripts/r2.sh copy <local> r2:dt-archive-media/<prefix>
# 1Password: VALIS / "API Credential" (username = R2 Access Key ID, credential = Secret Access Key).
# One `op` call per run → one Touch ID prompt at most.
set -euo pipefail
ITEM_ID="${R2_OP_ITEM_ID:-mejpdxyhxdwx4cmf4txrgh3nyi}"
ACCOUNT_ID="ec85acb3b08895ddce3ffff97db765cc"
json="$(op item get "$ITEM_ID" --vault VALIS --format json --reveal)"
field() { printf '%s' "$json" | /usr/bin/python3 -c 'import sys,json; d=json.load(sys.stdin); print(next(f.get("value","") for f in d["fields"] if f.get("id")==sys.argv[1] or f.get("label")==sys.argv[1]))' "$1" | tr -d '[:space:]'; }
export RCLONE_CONFIG_R2_TYPE=s3
export RCLONE_CONFIG_R2_PROVIDER=Cloudflare
export RCLONE_CONFIG_R2_ACCESS_KEY_ID="$(field username)"
export RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$(field credential)"
export RCLONE_CONFIG_R2_ENDPOINT="https://$ACCOUNT_ID.r2.cloudflarestorage.com"
export RCLONE_CONFIG_R2_ACL=private
export RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
unset json
if [[ "${1:-}" == "--env" ]]; then          # eval "$(scripts/r2.sh --env)"  → creds for several rclone runs, one prompt
  for v in TYPE PROVIDER ACCESS_KEY_ID SECRET_ACCESS_KEY ENDPOINT ACL NO_CHECK_BUCKET; do
    n="RCLONE_CONFIG_R2_$v"; printf 'export %s=%q\n' "$n" "${!n}"; done
  exit 0
fi
exec rclone "$@"
