#!/usr/bin/env python3
"""
Build downloadable dataset ZIPs (published images only, 800px previews + metadata.csv).

  .venv/bin/python scripts/build_downloads.py

Writes downloads/dt-archive-ai.zip, dt-archive-mood.zip, dt-archive-all.zip and
downloads/index.json (sizes/counts), served by the API at /downloads/.
Hidden / unpublished images and local file paths are never included.
"""
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.config import DATASETS, PROJECT, db_url  # noqa: E402

OUT = PROJECT / "downloads"
SETS = {"archive": ("dt-archive-ai.zip", "ai-archive"), "mood": ("dt-archive-mood.zip", "mood")}
README = """DT ARCHIVE — Dylan Tull
{what}
Images are 800px previews (metadata stripped). metadata.csv lists id, date, caption and tags.
Captions and tags are machine-generated. https://dylantull.com · https://non.company
"""


def rows(name):
    import psycopg2
    conn = psycopg2.connect(db_url(name))
    cur = conn.cursor()
    cur.execute("""SELECT id, to_char(made_at, 'YYYY-MM-DD'), made_at_source, width, height,
                          coalesce(manual_caption, suggested_caption), suggested_tags
                   FROM images WHERE is_published ORDER BY made_at NULLS LAST, id""")
    out = cur.fetchall()
    conn.close()
    return out


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    tmp = {k: OUT / (f + ".part") for k, (f, _) in SETS.items()}
    tmp["all"] = OUT / "dt-archive-all.zip.part"
    zips = {k: zipfile.ZipFile(p, "w", zipfile.ZIP_STORED, allowZip64=True) for k, p in tmp.items()}
    index = {}
    for name, (fname, folder) in SETS.items():
        deriv = DATASETS[name]["root"] / "derivatives"
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["file", "id", "date", "date_source", "width", "height", "caption", "tags"])
        n = 0
        for iid, date, src, wd, ht, cap, tags in rows(name):
            p = deriv / iid[:2] / f"{iid}_preview.jpg"
            if not p.exists():
                continue
            arc = f"{date or 'undated'}_{iid}.jpg"
            data = p.read_bytes()
            zips[name].writestr(arc, data)
            zips["all"].writestr(f"{folder}/{arc}", data)
            tag_s = "; ".join(f"{t['category']}:{t['value']}" for t in (tags or []) if isinstance(t, dict))
            w.writerow([arc, iid, date, {"filename": "exact", "metadata": "exact"}.get(src, "file date"), wd, ht, cap or "", tag_s])
            n += 1
            if n % 5000 == 0:
                print(f"  {name}: {n:,}", flush=True)
        what = ("AI imagery made by Dylan Tull, from early DALL·E to the latest models." if name == "archive"
                else "Curated reference images collected since 2010 (works by many artists; for study only).")
        for k, prefix in ((name, ""), ("all", f"{folder}/")):
            zips[k].writestr(prefix + "metadata.csv", buf.getvalue())
            zips[k].writestr(prefix + "README.txt", README.format(what=what))
        index[name] = {"file": fname, "count": n}
        print(f"{name}: {n:,} images")
    for z in zips.values():
        z.close()
    for k, p in tmp.items():
        final = p.with_suffix("")          # strip .part
        p.replace(final)
        key = k if k != "all" else "all"
        index.setdefault(key, {"file": final.name})
        index[key]["bytes"] = final.stat().st_size
    index["all"]["count"] = index["archive"]["count"] + index["mood"]["count"]
    index["built"] = time.strftime("%Y-%m-%d")
    (OUT / "index.json").write_text(json.dumps(index, indent=1))
    print(json.dumps(index, indent=1), f"\n{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
