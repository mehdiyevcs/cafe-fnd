"""Rebuild data/megafake.pkl from the MegaFake OSF archive using the released document identifiers.

Usage: python src/prep_megafake.py --archive DIR

results/megafake/ids.csv lists, for every row of the corpus, the archive file and the record key
of the document, so the exact 24,000-document balanced sample used in the paper is reproduced
row for row (label 1 = fake, 0 = LLM-rewritten legitimate news).
"""
import argparse, json, os
import pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser(); ap.add_argument("--archive", required=True)
a = ap.parse_args()
ids = pd.read_csv(f"{BASE}/results/megafake/ids.csv")
cache = {}
texts = []
for r in ids.itertuples():
    path = os.path.join(a.archive, os.path.relpath(r.file, "osfstorage-archive"))
    if path not in cache:
        cache[path] = json.load(open(path))
    d = cache[path]
    item = d[str(r.record_key)] if isinstance(d, dict) else d[int(r.record_key)]
    texts.append(item["generated_text"].strip())
df = pd.DataFrame({"text": texts, "label": ids.label.astype(int)})
os.makedirs(f"{BASE}/data", exist_ok=True)
df.to_pickle(f"{BASE}/data/megafake.pkl")
print(f"megafake: n={len(df)} fake={int((df.label == 1).sum())} real={int((df.label == 0).sum())}")
