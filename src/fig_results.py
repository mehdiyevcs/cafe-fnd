"""Result figures read from results/: accuracy of all models per corpus and the incremental fusion
(views added one at a time). Writes figures/fig_accuracy.{png,pdf}, figures/fig_incremental.{png,pdf}
and results/incremental_fusion.json."""
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{BASE}/figures"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42})
DS = ["welfake_recon", "megafake", "isot", "kaggle", "liar"]
NICE = {"welfake_recon": "WELFake", "megafake": "MegaFake", "isot": "ISOT", "kaggle": "Kaggle", "liar": "LIAR"}
ORDER = ["TFIDF+LogReg", "TFIDF+LinearSVM", "TFIDF+ComplementNB", "TFIDF+PassiveAggressive", "TFIDF+RandomForest",
         "VotingEnsemble_Verma", "DeltaTFIDF", "NBSVM", "CAFE-FND"]
LAB = {"TFIDF+LogReg": "TF-IDF+LR", "TFIDF+LinearSVM": "TF-IDF+SVM", "TFIDF+ComplementNB": "TF-IDF+CNB",
       "TFIDF+PassiveAggressive": "TF-IDF+PA", "TFIDF+RandomForest": "TF-IDF+RF", "VotingEnsemble_Verma": "Voting (Verma)",
       "DeltaTFIDF": "Delta-TF-IDF", "NBSVM": "NBSVM", "CAFE-FND": "CAFE-FND"}


def fig_accuracy():
    res = {ds: json.load(open(f"{BASE}/results/{ds}.json"))["models"] for ds in DS}
    nb = len(ORDER); colors = list(plt.cm.Blues(np.linspace(0.35, 0.9, nb - 1))) + [(0.85, 0.33, 0.16, 1.0)]
    fig, ax = plt.subplots(figsize=(6.64, 2.9)); gw, pad = 1.0, 0.35; bw = gw / (nb + 0.6)
    for gi, ds in enumerate(DS):
        x0 = gi * (gw + pad)
        for mi, m in enumerate(ORDER):
            ax.bar(x0 + mi * bw, 100 * res[ds][m]["accuracy"], bw * 0.92, color=colors[mi],
                   label=LAB[m] if gi == 0 else None, edgecolor="white", linewidth=0.3)
    ax.set_ylim(55, 101); ax.set_ylabel("Test accuracy (%)", fontsize=8)
    ax.set_xticks([gi * (gw + pad) + (nb - 1) * bw / 2 for gi in range(5)]); ax.set_xticklabels([NICE[d] for d in DS], fontsize=8)
    ax.tick_params(axis="y", labelsize=7.5); ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(ncol=5, fontsize=7, loc="lower center", framealpha=0.95, bbox_to_anchor=(0.5, -0.36))
    fig.savefig(f"{OUT}/fig_accuracy.png"); fig.savefig(f"{OUT}/fig_accuracy.pdf"); plt.close(fig)


def fig_incremental():
    VIEWS = ["sgd_char", "hgb_style", "svm_logodds", "cnb_word"]
    steps = ["character", "+stylometric", "+log-odds", "+generative\n(= CAFE-FND)"]
    fig, axes = plt.subplots(1, 5, figsize=(6.64, 1.9)); inc = {}
    for ax, ds in zip(axes, DS):
        rd = f"{BASE}/results/{ds}"; sp = np.load(f"{rd}/split.npz"); y = pd.read_pickle(f"{BASE}/data/{ds}.pkl")["label"].values
        ytr, yte = y[sp["tri"]], y[sp["tei"]]
        oof = np.column_stack([np.load(f"{rd}/cafe_{v}.npz")["oof"] for v in VIEWS])
        tst = np.column_stack([np.load(f"{rd}/cafe_{v}.npz")["test"] for v in VIEWS])
        acc = [100 * (LogisticRegression(max_iter=1000).fit(oof[:, :k], ytr).predict(tst[:, :k]) == yte).mean() for k in range(1, 5)]
        inc[ds] = acc; ax.plot(range(4), acc, marker="o", lw=1.6, ms=3.5, color="#d4541f")
        for k, a in enumerate(acc):
            if k and abs(a - acc[k - 1]) < 1e-9: continue
            ax.annotate(f"{a:.2f}", (k, a), textcoords="offset points", xytext=(0, 5 if k % 2 == 0 else -9), ha="center", fontsize=5.8)
        lo, hi = min(acc), max(acc); m = max(hi - lo, 0.25) * 0.45; ax.set_ylim(lo - m, hi + m)
        ax.set_title(NICE[ds], fontsize=8.5); ax.set_xticks(range(4)); ax.set_xticklabels(steps, rotation=40, ha="right", fontsize=6.5)
        ax.tick_params(axis="y", labelsize=6.5); ax.grid(axis="y", ls=":", alpha=0.5)
    axes[0].set_ylabel("Test accuracy (%)", fontsize=7.5)
    fig.savefig(f"{OUT}/fig_incremental.png"); fig.savefig(f"{OUT}/fig_incremental.pdf"); plt.close(fig)
    json.dump(inc, open(f"{BASE}/results/incremental_fusion.json", "w"), indent=2); return inc


if __name__ == "__main__":
    fig_accuracy(); print(json.dumps(fig_incremental(), indent=1))
