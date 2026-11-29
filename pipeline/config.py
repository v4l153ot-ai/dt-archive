"""
Visual Atlas — dataset registry.

Each dataset has its own source folder, working directory (checkpoints, layouts,
derivatives) and Postgres database. Scripts pick the dataset from ATLAS_DATASET
(default "archive"), e.g.:

    ATLAS_DATASET=mood ./scripts/atlas.sh refresh
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
PG_BASE = os.environ.get("ATLAS_PG", "postgresql://atlas:atlas@localhost:5432")

DATASETS: dict[str, dict] = {
    "archive": {
        "label": "Archive",
        "source": os.path.expanduser("~/Documents/DYLAN AI ART"),
        "root": PROJECT,                      # original layout, kept in place
        "db": "visual_atlas",
        "private_folders": [],
    },
    "mood": {
        "label": "Mood",
        "source": os.path.expanduser("~/Documents/RESEARCH"),
        "root": PROJECT / "datasets" / "mood",
        "db": "visual_atlas_mood",
        # Top-level folders indexed but NOT published (hidden from the public site).
        "private_folders": ["PERSONAL PHOTOS", "TRUST & LEGAL SUPER PACKAGE", "INVESTORS"],
        "min_side": 100,                      # skip icons / spacer gifs
    },
}

NAME = os.environ.get("ATLAS_DATASET", "archive")
if NAME not in DATASETS:
    raise SystemExit(f"Unknown ATLAS_DATASET={NAME!r}; choose from {list(DATASETS)}")
CFG = DATASETS[NAME]

ROOT: Path = Path(os.environ["ATLAS_ROOT_OVERRIDE"]) if os.environ.get("ATLAS_ROOT_OVERRIDE") else CFG["root"]
SOURCE_DIR: str = os.environ.get("ATLAS_SOURCE", CFG["source"])
CHECKPOINTS = ROOT / "checkpoints"
LAYOUTS = ROOT / "layouts"
DERIVATIVES = ROOT / "derivatives"
LOGS = ROOT / "logs"
STATE_FILE = CHECKPOINTS / "index_state.json"
for _d in (CHECKPOINTS, LAYOUTS, DERIVATIVES, LOGS):
    _d.mkdir(parents=True, exist_ok=True)


def db_url(name: str = NAME) -> str:
    # Legacy: DATABASE_URL only ever applies to the archive dataset.
    if name == "archive" and os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    return f"{PG_BASE}/{DATASETS[name]['db']}"


DB_URL = db_url()


def is_private_path(relative_path: str, name: str = NAME) -> bool:
    top = relative_path.replace("\\", "/").split("/", 1)[0]
    return top in DATASETS[name].get("private_folders", [])


def hidden_ids(name: str = NAME) -> set[str]:
    """Content-filtered IDs (checkpoints/hidden_ids.json, written by scripts/hide_content.py)."""
    import json
    p = DATASETS[name]["root"] / "checkpoints" / "hidden_ids.json"
    return set(json.loads(p.read_text())) if p.exists() else set()


def private_ids(state: dict, name: str = NAME) -> set[str]:
    """IDs that stay unpublished: ANY copy inside a private folder, or content-filtered."""
    return {it["id"] for it in state.get("processed", [])
            if it.get("id") and is_private_path(it.get("relative_path", ""), name)} | hidden_ids(name)
