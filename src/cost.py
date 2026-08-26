"""Training and inference cost of CAFE-FND against the neural detectors.

CAFE-FND training time per corpus is summed from the run logs (results/run_*.log: vectorisation of the
four views, their 3-fold out-of-fold training and refit, and the meta-learner). Inference throughput is
measured here on one CPU core. Energy is an upper bound, board power times wall-clock time:
400 W for the NVIDIA A100 used for the neural models and 15 W attributed to one CPU core.
Writes results/cafe_cost.json and results/cost/{summary.json, table.csv, table.md}.
"""
import os, re, sys, json, glob, time, numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{BASE}/results/cost"; os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("OMP_NUM_THREADS", "1"); sys.path.insert(0, f"{BASE}/src")
from cafe_fnd import CafeFnd
GPU_W, CPU_W = 400.0, 15.0
DS = ["welfake_recon", "megafake", "isot", "kaggle", "liar"]
NICE = {"welfake_recon": "WELFake", "megafake": "MegaFake", "isot": "ISOT", "kaggle": "Kaggle", "liar": "LIAR"}

cost = {}
for log in sorted(glob.glob(f"{BASE}/results/run_*.log")):
    for line in open(log):
        m = re.match(r"\[([\w_]+)\] (?:vec|view|cafe) [\w_]+: ([\d.]+)s", line.strip())
        if m: cost[m.group(1)] = cost.get(m.group(1), 0.0) + float(m.group(2))
json.dump({k: round(v, 1) for k, v in cost.items()}, open(f"{BASE}/results/cafe_cost.json", "w"), indent=2)

neu = pd.read_csv(f"{BASE}/results/neural/table.csv")
thr = {}
for ds in DS:
    df = pd.read_pickle(f"{BASE}/data/{ds}.pkl"); sp = np.load(f"{BASE}/results/{ds}/split.npz")
    X = [t[:3000] for t in df.text]; y = df.label.values
    tr = [X[i] for i in sp["tri"]][:8000]; ytr = y[sp["tri"]][:8000]; te = [X[i] for i in sp["tei"]][:2000]
    m = CafeFnd().fit(tr, ytr)
    t0 = time.time(); m.predict(te); thr[ds] = len(te) / (time.time() - t0)
    print(f"{ds:16s} inference {thr[ds]:8.1f} docs/s on one CPU core")

rows, summary = [], {}
for ds in DS:
    ct = cost[ds]
    n = neu[(neu.corpus == ds) & (neu.model.isin(["roberta", "distilbert"]))]
    ntr = {r.model: r.train_s for r in n.itertuples()}
    nthr = {}
    for mdl in ("roberta", "distilbert"):
        f = f"{BASE}/results/{ds}/base_{mdl}.json"
        if os.path.exists(f): nthr[mdl] = json.load(open(f)).get("docs_per_sec")
    e_cpu = ct * CPU_W / 3600.0; e_gpu = ntr.get("roberta", float("nan")) * GPU_W / 3600.0
    summary[ds] = dict(cafe_train_s=ct, roberta_train_s=ntr.get("roberta"), distilbert_train_s=ntr.get("distilbert"),
                       cafe_infer_docs_per_s=thr[ds], roberta_infer_docs_per_s=nthr.get("roberta"),
                       cafe_train_Wh=e_cpu, roberta_train_Wh=e_gpu, energy_ratio=e_gpu / e_cpu if e_cpu else None)
    rows.append((NICE[ds], f"{ct:.0f}", f"{ntr.get('roberta', float('nan')):.0f}", f"{e_cpu:.2f}", f"{e_gpu:.1f}",
                 f"{e_gpu / e_cpu:.0f}x", f"{thr[ds]:.0f}", f"{nthr.get('roberta', float('nan')):.0f}"))
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
t = pd.DataFrame(rows, columns=["Corpus", "CAFE train s (CPU)", "RoBERTa train s (GPU)", "CAFE train Wh", "RoBERTa train Wh",
                                "Energy ratio", "CAFE docs/s (CPU)", "RoBERTa docs/s (GPU)"])
t.to_csv(f"{OUT}/table.csv", index=False); open(f"{OUT}/table.md", "w").write(t.to_markdown(index=False) + "\n")
print(); print(t.to_string(index=False))
