#!/usr/bin/env python3
"""
Visual Atlas — determine when each image was made.

Priority (first hit wins), recorded in made_at_source:
  1. filename   — timestamps written by the generator into the filename
                  DALL·E "2022-08-06 21.05.50", hf_20260406_040641, SD 20220904033231_00000,
                  screencapture-…-2023-07-31-12_08_56
  2. metadata   — EXIF DateTimeOriginal/DateTime, XMP CreateDate/DateCreated, PNG "Creation Time"
  3. file       — filesystem creation time (min of birthtime and mtime; both are preserved here)
Times are local wall-clock (as written by the tools / macOS).

Writes checkpoints/made_at.json and updates images.made_at / made_at_source in Postgres.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from pipeline import config as C  # noqa: E402

STATE = C.STATE_FILE
OUT = C.CHECKPOINTS / "made_at.json"
DB_URL = C.DB_URL

LO, HI = datetime(2015, 1, 1), datetime.now()

FILENAME_PATTERNS = [
    re.compile(r"(?P<y>20\d{2})-(?P<m>\d{2})-(?P<d>\d{2})[ _](?P<H>\d{2})\.(?P<M>\d{2})\.(?P<S>\d{2})"),   # DALL·E
    re.compile(r"(?P<y>20\d{2})(?P<m>\d{2})(?P<d>\d{2})_(?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})"),            # hf_
    re.compile(r"(?<!\d)(?P<y>20\d{2})(?P<m>\d{2})(?P<d>\d{2})(?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})(?!\d)"), # SD timestring
    re.compile(r"(?P<y>20\d{2})-(?P<m>\d{2})-(?P<d>\d{2})-(?P<H>\d{2})_(?P<M>\d{2})_(?P<S>\d{2})"),        # screencapture
    re.compile(r"(?P<y>20\d{2})-(?P<m>\d{2})-(?P<d>\d{2})(?!\d)"),                                          # bare date
]
XMP_RE = re.compile(rb'(?:CreateDate|DateCreated|DateTimeOriginal)[=>"\s]+"?(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?)')


def ok(dt: datetime | None) -> datetime | None:
    return dt if dt and LO <= dt <= HI else None


def from_filename(name: str) -> datetime | None:
    for p in FILENAME_PATTERNS:
        m = p.search(name)
        if not m:
            continue
        g = m.groupdict()
        try:
            dt = datetime(int(g["y"]), int(g["m"]), int(g["d"]),
                          int(g.get("H") or 0), int(g.get("M") or 0), int(g.get("S") or 0))
        except ValueError:
            continue
        if ok(dt):
            return dt
    return None


def from_metadata(path: str) -> datetime | None:
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(0x8769) if exif else {}
            for v in (sub.get(36867), sub.get(36868), exif.get(306) if exif else None):
                if v:
                    try:
                        dt = ok(datetime.strptime(str(v).strip()[:19], "%Y:%m:%d %H:%M:%S"))
                        if dt:
                            return dt
                    except ValueError:
                        pass
            x = im.info.get("xmp") or im.info.get("XML:com.adobe.xmp")
            if x:
                if isinstance(x, str):
                    x = x.encode()
                m = XMP_RE.search(x)
                if m:
                    s = m.group(1).decode()
                    dt = ok(datetime.fromisoformat(s if len(s) > 16 else s + ":00"))
                    if dt:
                        return dt
            ct = im.info.get("Creation Time")
            if ct:
                for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%a, %d %b %Y %H:%M:%S"):
                    try:
                        dt = ok(datetime.strptime(str(ct).strip()[:24].split("+")[0].strip(), fmt))
                        if dt:
                            return dt
                    except ValueError:
                        pass
    except Exception:
        pass
    return None


def from_file(path: str) -> datetime | None:
    st = os.stat(path)
    ts = min(getattr(st, "st_birthtime", st.st_mtime), st.st_mtime)
    return datetime.fromtimestamp(ts)


def main() -> None:
    state = json.loads(STATE.read_text())
    out: dict[str, dict] = {}
    counts = {"filename": 0, "metadata": 0, "file": 0}
    for it in state["processed"]:
        img_id, path = it.get("id"), it.get("source_path")
        if not img_id or not path or not os.path.exists(path):
            continue
        dt, src = from_filename(it.get("filename", "")), "filename"
        if not dt:
            dt, src = from_metadata(path), "metadata"
        if not dt:
            dt, src = from_file(path), "file"
        # duplicates share an id: keep the earliest
        prev = out.get(img_id)
        if prev and prev["made_at"] <= dt.isoformat():
            continue
        if prev:
            counts[prev["source"]] -= 1
        out[img_id] = {"made_at": dt.isoformat(timespec="seconds"), "source": src}
        counts[src] += 1

    OUT.write_text(json.dumps(out))
    dates = sorted(v["made_at"] for v in out.values())
    print(f"Dated {len(out)} images: {counts}  range {dates[0][:10]} → {dates[-1][:10]}")

    if "--no-db" in sys.argv:
        return
    import psycopg2
    from psycopg2.extras import execute_batch
    conn = psycopg2.connect(DB_URL)
    cur = conn.cursor()
    cur.execute((PROJECT / "supabase" / "migrations" / "0002_made_at.sql").read_text())
    execute_batch(cur, "UPDATE images SET made_at = %s, made_at_source = %s WHERE id = %s",
                  [(v["made_at"], v["source"], k) for k, v in out.items()], page_size=1000)
    conn.commit()
    cur.execute("SELECT count(*) FROM images WHERE made_at IS NOT NULL")
    print(f"DB: {cur.fetchone()[0]} images have made_at")
    conn.close()


if __name__ == "__main__":
    main()
