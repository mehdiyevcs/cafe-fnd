"""Calibration on the test set: expected calibration error (15 equal-width bins) and Brier score for the
CAFE-FND meta-learner, the plain mean of the four view probabilities, the TF-IDF logistic-regression
baseline and any neural model whose probabilities are present. Also draws the reliability diagrams.
Writes results/calibration.json, results/calibration.md and figures/fig_reliability.{png,pdf}."""
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{BASE}/figures"; os.makedirs(OUT, exist_ok=True)
VIEWS = ["sgd_char", "hgb_style", "svm_logodds", "cnb_word"]; DS = ["welfake_recon", "megafake", "isot", "kaggle", "liar"]
NICE = {"welfake_recon": "WELFake", "megafake": "MegaFake", "isot": "ISOT", "kaggle": "Kaggle", "liar": "LIAR"}; BINS = 15


def ece(p, y):
    idx = np.minimum((p * BINS).astype(int), BINS - 1); e = 0.0
    for b in range(BINS):
        m = idx == b
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability(p, y):
    idx = np.minimum((p * BINS).astype(int), BINS - 1); xs, ys = [], []
    for b in range(BINS):
        m = idx == b
        if m.sum() >= 5: xs.append(p[m].mean()); ys.append(y[m].mean())
    return np.array(xs), np.array(ys)


out, curves = {}, {}
for ds in DS:
    rd = f"{BASE}/results/{ds}"; df = pd.read_pickle(f"{BASE}/data/{ds}.pkl"); sp = np.load(f"{rd}/split.npz")
    X = np.array([t[:3000] for t in df.text], dtype=object); y = df.label.values; tri, tei = sp["tri"], sp["tei"]; ytr, yte = y[tri], y[tei]
    oof = np.column_stack([np.load(f"{rd}/cafe_{v}.npz")["oof"] for v in VIEWS]); tst = np.column_stack([np.load(f"{rd}/cafe_{v}.npz")["test"] for v in VIEWS])
    p_cafe = LogisticRegression(max_iter=1000).fit(oof, ytr).predict_proba(tst)[:, 1]
    probs = {"CAFE-FND": p_cafe, "Mean of views": tst.mean(1)}
    cache = f"{rd}/prob_TFIDF_LogReg.npy"
    if not os.path.exists(cache):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=40000, sublinear_tf=True)
        lr = LogisticRegression(C=4, max_iter=1000).fit(v.fit_transform(X[tri]), ytr)
        np.save(cache, lr.predict_proba(v.transform(X[tei]))[:, 1])
    probs["TF-IDF+LR"] = np.load(cache)
    for t in ["distilbert", "bert", "roberta", "deberta", "bilstm_att"]:
        if os.path.exists(f"{rd}/prob_{t}.npy"): probs[t] = np.load(f"{rd}/prob_{t}.npy")
    out[ds] = {k: dict(ece=ece(p, yte), brier=float(np.mean((p - yte) ** 2)), acc=float(((p > 0.5) == yte).mean())) for k, p in probs.items()}
    curves[ds] = {k: reliability(p, yte) for k, p in probs.items() if k in ("CAFE-FND", "Mean of views", "TF-IDF+LR")}
    print(ds, {k: (round(v["ece"], 4), round(v["brier"], 4)) for k, v in out[ds].items()})
json.dump(out, open(f"{BASE}/results/calibration.json", "w"), indent=2)
cols = ["CAFE-FND", "Mean of views", "TF-IDF+LR"]
rows = ["| Corpus | " + " | ".join(f"{k} ECE | {k} Brier" for k in cols) + " |", "|---|" + "---|" * 6]
for ds in DS: rows.append(f"| {NICE[ds]} | " + " | ".join(f"{out[ds][k]['ece']:.4f} | {out[ds][k]['brier']:.4f}" for k in cols) + " |")
open(f"{BASE}/results/calibration.md", "w").write("\n".join(rows) + "\n")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 5, figsize=(6.64, 1.65))
COL = {"CAFE-FND": "#2a78d6", "Mean of views": "#8a8a84", "TF-IDF+LR": "#e34948"}
for ax, ds in zip(axes, DS):
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#bbbbbb")
    for k, (xs, ys) in curves[ds].items():
        ax.plot(xs, ys, marker="o", ms=2.0, lw=1.0, color=COL[k], label=k if ds == DS[0] else None)
    ax.set_title(NICE[ds], fontsize=8); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1])
    ax.tick_params(labelsize=6.5); ax.set_xlabel("predicted P(fake)", fontsize=6.5); ax.set_aspect("equal")
    if ds != DS[0]: ax.set_yticklabels([])
axes[0].set_ylabel("observed fake rate", fontsize=6.5)
fig.legend(loc="lower center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.12))
fig.savefig(f"{OUT}/fig_reliability.png"); fig.savefig(f"{OUT}/fig_reliability.pdf")
print(open(f"{BASE}/results/calibration.md").read())
