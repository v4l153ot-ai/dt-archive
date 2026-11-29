#!/usr/bin/env bash
# Register the first available workers.dev subdomain from a list (account-wide, one-time).
TOKEN=$(grep -E '^oauth_token' ~/.wrangler/config/default.toml | cut -d'"' -f2)
A=ec85acb3b08895ddce3ffff97db765cc
for n in "$@"; do
  r=$(curl -s -X PUT "https://api.cloudflare.com/client/v4/accounts/$A/workers/subdomain" \
        -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' -d "{\"subdomain\":\"$n\"}")
  if echo "$r" | grep -q '"success": *true'; then echo "REGISTERED $n"; exit 0; fi
  echo "$n: $(echo "$r" | grep -o '"message": *"[^"]*"' | head -1)"
done
exit 1
