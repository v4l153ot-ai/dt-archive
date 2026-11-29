#!/usr/bin/env python3
"""
Read-only checks of the public DT ARCHIVE site (no changes are made).

  .venv/bin/python scripts/check_live.py [BASE_URL]

Checks: both collections load, image download works, hidden Mood images can't be
downloaded / aren't served / don't appear in search, ZIP downloads respond, bad paths rejected.
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

U = (sys.argv[1] if len(sys.argv) > 1 else "https://sara-marco-conviction-quantitative.trycloudflare.com").rstrip("/")
HIDDEN = Path(__file__).resolve().parent.parent / "datasets/mood/checkpoints/hidden_ids.json"
UA = {"User-Agent": "Mozilla/5.0 (DT-ARCHIVE check_live)"}
ok_all = True


def req(path, data=None, rng=None):
    h = {"content-type": "application/json", **UA} if data is not None else dict(UA)
    if rng:
        h["Range"] = rng
    r = urllib.request.Request(U + path, data=json.dumps(data).encode() if data is not None else None, headers=h)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read(400000)
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()[:300]
    except Exception as e:
        return None, {}, str(e).encode()


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")


s, _, b = req("/api/datasets")
ds = json.loads(b)["datasets"] if s == 200 else []
check("site + collections load", s == 200 and all(d["available"] for d in ds), str([(d["id"], d["count"]) for d in ds]))
s, _, b = req("/")
check("homepage", s == 200 and b"DT ARCHIVE" in b)

s, _, b = req("/api/archive/search", {"query": "ufo", "limit": 1})
aid = json.loads(b)["results"][0]["image_id"]
s, h, b = req(f"/api/archive/download/{aid}")
check("archive image download", s == 200 and b[:3] == b"\xff\xd8\xff" and "attachment" in h.get("content-disposition", ""),
      f"{len(b):,} bytes, {h.get('content-disposition')}")
s, _, b = req("/api/mood/search", {"query": "concrete building", "limit": 1})
mid = json.loads(b)["results"][0]["image_id"]
s, h, b = req(f"/api/mood/download/{mid}")
check("mood image download", s == 200 and b[:3] == b"\xff\xd8\xff", f"{len(b):,} bytes")

hid = json.loads(HIDDEN.read_text())
sample = hid[:10] + hid[-10:]
codes = {req(f"/api/mood/download/{x}")[0] for x in sample} | {req(f"/media/mood/{x[:2]}/{x}_thumb.jpg")[0] for x in sample}
check("hidden images: download + media blocked", codes == {404}, f"codes {sorted(codes, key=str)}")
leak = 0
for q in ["nude", "naked woman", "lingerie", "sexy woman", "bikini", "topless", "shirtless man", "erotic"]:
    s, _, b = req("/api/mood/search", {"query": q, "limit": 300})
    leak += len({r["image_id"] for r in json.loads(b)["results"]} & set(hid))
check("hidden images absent from search (8 queries × top 300)", leak == 0, f"leaks {leak}")
s, _, b = req("/api/mood/similar", {"image_id": hid[0], "limit": 5})
check("hidden image not usable for 'more like this'", s == 404, f"code {s}")

s, _, b = req("/api/downloads")
idx = json.loads(b) if s == 200 else {}
check("download index", s == 200 and {"archive", "mood", "all"} <= set(idx), json.dumps({k: idx[k].get("count") for k in ("archive", "mood", "all") if k in idx}))
for z in ("dt-archive-ai.zip", "dt-archive-mood.zip", "dt-archive-all.zip"):
    s, h, b = req(f"/downloads/{z}", rng="bytes=0-1023")
    check(f"zip {z}", s in (200, 206) and b[:2] == b"PK", f"code {s} {h.get('content-range') or h.get('content-length')}")

for bad in ("/downloads/index.json", "/downloads/..%2F..%2Fapi%2Fserver.py", "/api/archive/download/..%2F..%2Fetc",
            "/api/archive/download/zzzzzzzzzzzzzzzz"):
    s = req(bad)[0]
    check(f"rejects {bad}", s in (404, 400, 422), f"code {s}")

s, _, b = req(f"/api/archive/images/by_ids", None)
s, _, b = req("/api/archive/search", {"query": "x" * 600})
check("long query rejected", s == 400, f"code {s}")
s, _, b = req("/api/archive/images/by_ids".replace("by_ids", "by_ids"), None)
r = urllib.request.Request(U + "/api/archive/images/by_ids", data=json.dumps([aid]).encode(), headers={"content-type": "application/json", **UA})
meta = json.loads(urllib.request.urlopen(r, timeout=30).read())["images"][aid]
check("no local paths in public metadata", not any(k in meta for k in ("relative_path", "source_path", "exif_metadata")),
      f"keys {sorted(meta)}")

print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
