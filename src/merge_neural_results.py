"""Merge the outputs of the neural scripts (<dir>/<corpus>/{pred,prob}_<tag>.npy, base_<tag>.json) into
results/<corpus>/ (or results/<corpus>_s<seed>/ for tags ending in _s<seed>) and rebuild the neural
comparison table with McNemar tests against CAFE-FND. Writes results/neural/{table.csv, table.md}.
Usage: python src/merge_neural_results.py /path/to/neural_outputs"""
import os, sys, json, glob, shutil, re, numpy as np, pandas as pd
from scipy.stats import binom
from sklearn.metrics import f1_score
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = sys.argv[1] if len(sys.argv) > 1 else f"{BASE}/results_neural"


def mcnemar(a, b, y):
    a_ok, b_ok = a == y, b == y; n01 = int((a_ok & ~b_ok).sum()); n10 = int((~a_ok & b_ok).sum()); n = n01 + n10
    return 1.0 if n == 0 else float(min(2 * binom.cdf(min(n01, n10), n, 0.5), 1.0))


for f in glob.glob(f"{SRC}/*/base_*.json"):
    ds = os.path.basename(os.path.dirname(f)); tag = os.path.basename(f)[5:-5]; m = re.match(r"(.+)_s(\d+)$", tag)
    dst = f"{BASE}/results/{ds}" + (f"_s{m.group(2)}" if m else ""); os.makedirs(dst, exist_ok=True)
    short = m.group(1) if m else tag
    for kind, ext in (("base_", ".json"), ("pred_", ".npy"), ("prob_", ".npy")):
        src = f"{os.path.dirname(f)}/{kind}{tag}{ext}"
        if os.path.exists(src): shutil.copy(src, f"{dst}/{kind}{short}{ext}")

NEURAL = ["distilbert", "bert", "roberta", "deberta", "bilstm_att"]; rows = []
cost = json.load(open(f"{BASE}/results/cafe_cost.json")) if os.path.exists(f"{BASE}/results/cafe_cost.json") else {}
for ds in ["welfake_recon", "megafake", "isot", "kaggle", "liar", "welfake_recon_clean", "isot_clean", "kaggle_clean"]:
    rd = f"{BASE}/results/{ds}"
    if not os.path.exists(f"{rd}/pred_CAFE-FND.npy"): continue
    y = pd.read_pickle(f"{BASE}/data/{ds}.pkl")["label"].values[np.load(f"{rd}/split.npz")["tei"]]
    cafe = np.load(f"{rd}/pred_CAFE-FND.npy"); cm = json.load(open(f"{rd}/base_CAFE-FND.json"))
    rows.append(dict(corpus=ds, model="CAFE-FND", acc=100 * cm["accuracy"], macro_f1=100 * cm["macro_f1"],
                     train_s=cost.get(ds) or cm.get("secs"), hw="CPU, one core", p_vs_cafe=None))
    for t in NEURAL:
        if os.path.exists(f"{rd}/base_{t}.json"):
            m = json.load(open(f"{rd}/base_{t}.json")); p = np.load(f"{rd}/pred_{t}.npy")
            rows.append(dict(corpus=ds, model=t, acc=100 * m["accuracy"], macro_f1=100 * m["macro_f1"],
                             train_s=m.get("train_secs"), hw=m.get("hardware"), p_vs_cafe=mcnemar(cafe, p, y)))
    if os.path.exists(f"{rd}/prob_roberta.npy") and os.path.exists(f"{rd}/prob_deberta.npy"):
        p = ((np.load(f"{rd}/prob_roberta.npy") + np.load(f"{rd}/prob_deberta.npy")) / 2 > 0.5).astype(int)
        tr = [json.load(open(f"{rd}/base_{m}.json")).get("train_secs") for m in ("roberta", "deberta")]
        rows.append(dict(corpus=ds, model="roberta+deberta ens.", acc=100 * (p == y).mean(),
                         macro_f1=100 * f1_score(y, p, average="macro"), train_s=sum(x for x in tr if x),
                         hw=json.load(open(f"{rd}/base_roberta.json")).get("hardware"), p_vs_cafe=mcnemar(cafe, p, y)))
os.makedirs(f"{BASE}/results/neural", exist_ok=True); df = pd.DataFrame(rows); df.to_csv(f"{BASE}/results/neural/table.csv", index=False)
if len(df): open(f"{BASE}/results/neural/table.md", "w").write(df.round(3).to_markdown(index=False)); print(df.round(3).to_string(index=False))
