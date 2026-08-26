"""MegaFake test accuracy per generator, domain and generation strategy for CAFE-FND, the two strongest
classical baselines and any neural model whose predictions are present. Writes results/megafake/breakdown.csv."""
import os, numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RD = f"{BASE}/results/megafake"
ids = pd.read_csv(f"{RD}/ids.csv"); sp = np.load(f"{RD}/split.npz"); te = ids.iloc[sp["tei"]].reset_index(drop=True)
y = te.label.values
models = {"CAFE-FND": "CAFE-FND", "TFIDF+LinearSVM": "TFIDF_LinearSVM", "NBSVM": "NBSVM"}
for extra in ["distilbert", "bert", "roberta", "deberta", "bilstm_att"]:
    if os.path.exists(f"{RD}/pred_{extra}.npy"): models[extra] = extra
preds = {k: np.load(f"{RD}/pred_{v}.npy") for k, v in models.items()}
rows = []
for by in [["generator"], ["domain"], ["generator", "domain"], ["strategy"]]:
    for key, g in te.groupby(by):
        r = {"group": " / ".join(by), "value": key if isinstance(key, str) else " / ".join(key), "n": len(g)}
        for k, p in preds.items(): r[k] = 100 * (p[g.index] == y[g.index]).mean()
        rows.append(r)
df = pd.DataFrame(rows).round(2); df.to_csv(f"{RD}/breakdown.csv", index=False); print(df.to_string(index=False))
