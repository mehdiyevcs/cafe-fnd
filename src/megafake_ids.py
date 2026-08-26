"""Map every row of data/megafake.pkl back to its record in the MegaFake archive and write
results/megafake/ids.csv (row, split, label, generator, domain, strategy, file, record_key, origin_id).

Usage: python src/megafake_ids.py --archive DIR
"""
import argparse, json, os, glob, numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--archive", required=True)
a = ap.parse_args()
df = pd.read_pickle(f"{BASE}/data/megafake.pkl"); idx = {t: i for i, t in enumerate(df.text)}
sp = np.load(f"{BASE}/results/megafake/split.npz")
split = np.array(["train"] * len(df), dtype=object); split[sp["tei"]] = "test"
found = {}
for cell in ["glm_gossip", "glm_polifact", "llama3_gossip", "llama3_polifact"]:
    gen, dom = cell.split("_")
    for f in sorted(glob.glob(f"{a.archive}/{cell}/*.json")):
        d = json.load(open(f)); strat = os.path.basename(f).split("_", 1)[1].replace(".json", "")
        items = d.items() if isinstance(d, dict) else enumerate(d)
        for k, it in items:
            t = (it.get("generated_text") or "").strip() if isinstance(it, dict) else ""
            if t in idx and idx[t] not in found:
                rid = it.get("origin_id") or (f"{it.get('doc_1_id')}+{it.get('doc_2_id')}" if "doc_1_id" in it else str(k))
                found[idx[t]] = dict(generator=gen, domain=dom, strategy=strat,
                                     file=os.path.join("osfstorage-archive", cell, os.path.basename(f)),
                                     record_key=str(k), origin_id=rid)
out = pd.DataFrame([dict(row=i, split=split[i], label=int(df.label[i]), **found[i]) for i in range(len(df))])
out.to_csv(f"{BASE}/results/megafake/ids.csv", index=False)
print("rows mapped:", len(out), "/", len(df))
print(out.groupby(["generator", "domain", "strategy", "label"]).size().unstack(fill_value=0))
