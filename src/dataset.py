"""CUPID loader. Text passed to retrieval stays separate from annotations."""
from collections import defaultdict
from hashlib import sha256
import json
import pyarrow.parquet as pq
from .download import DATA, ROOT, valid

DERIVED = ROOT / "data" / "cupid" / "derived"
REPORTS = ROOT / "reports"
SEED = 20261225

def load_rows():
    if not valid(DATA.name, DATA.read_bytes()):
        raise ValueError("CUPID checksum mismatch")
    return pq.read_table(DATA).to_pylist()

def make_splits(rows):
    """Course split, not an official CUPID split. Pilot is part of dev."""
    by_user = defaultdict(list)
    for i, r in enumerate(rows):
        by_user[r['persona_id']].append(i)
    order = sorted(by_user, key=lambda uid: sha256(f"{SEED}|{uid}".encode()).digest())
    def indices(users):
        return [i for u in users for i in by_user[u]]
    return {"pilot": indices(order[:10]), "dev": indices(order[:50]),
            "holdout": indices(order[50:])}

def retrieval_input(row):
    return {"query": row["current_request"],
            "memories": [{"position": i, "messages": h["dialogue"]}
                         for i, h in enumerate(row["prior_interactions"], 1)]}

def load_split(name="pilot"):
    rows = load_rows()
    indices = json.loads((DERIVED / "splits.json").read_text())[name]
    for i in indices:
        yield i, retrieval_input(rows[i])
