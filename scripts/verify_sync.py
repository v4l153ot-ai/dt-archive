"""Verify the index, DB, layouts and atlas all match the source folder."""
import json, os, urllib.request
import psycopg2

P = "/Users/valis/Documents/HERMES/visual-atlas"
get = lambda u: json.loads(urllib.request.urlopen("http://localhost:8000" + u, timeout=15).read())
h = get("/health"); L = get("/layout?layout_type=umap&dim=2"); ti = get("/tags/index")
man = get("/media/atlas/manifest.json")
print("API embeddings:", h["embeddings_loaded"], "| layout unique:", len(set(L["image_ids"])),
      "| tag index:", len(ti["items"]), "| atlas items:", len(man["items"]))
st = json.load(open(f"{P}/checkpoints/index_state.json"))
print("index entries whose source file is gone:", sum(not os.path.exists(i["source_path"]) for i in st["processed"]))
live = {i["id"] for i in st["processed"] if i.get("id")}
cur = psycopg2.connect("postgresql://atlas:atlas@localhost:5432/visual_atlas").cursor()
cur.execute("select id from images"); dbids = {r[0] for r in cur.fetchall()}
cur.execute("select count(*) from embeddings"); emb = cur.fetchone()[0]
print("DB images:", len(dbids), "embeddings:", emb, "| DB ids not in index:", len(dbids - live),
      "| layout ids not in index:", len(set(L["image_ids"]) - live))
