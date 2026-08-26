"""Four supervised term weightings inside one identical pipeline (sublinear tf x weight, L2-normalised
rows, linear SVM): signed class log-odds, its absolute value, the Delta-IDF magnitude and the NBSVM
log-count ratio. Reports accuracy and the share of test documents on which each weighting gives the
same prediction as the signed log-odds. Writes results/weighting_equivalence/{summary.json, table.csv, table.md}."""
import os, json, numpy as np, pandas as pd, scipy.sparse as ssp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import LinearSVC
from sklearn.preprocessing import normalize
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{BASE}/results/weighting_equivalence"; os.makedirs(OUT, exist_ok=True)
DS = ["welfake_recon", "megafake", "isot", "kaggle", "liar"]
NICE = {"welfake_recon": "WELFake", "megafake": "MegaFake", "isot": "ISOT", "kaggle": "Kaggle", "liar": "LIAR"}
ALPHA = 1.0


def weights(M, y, kind):
    pres = (M > 0).astype(np.float64); nf = max(int((y == 1).sum()), 1); nr = max(int((y == 0).sum()), 1)
    dff = np.asarray(pres[y == 1].sum(0)).ravel(); dfr = np.asarray(pres[y == 0].sum(0)).ravel()
    if kind in ("signed", "abs"):
        w = np.log((dff + ALPHA) / (nf + 2 * ALPHA)) - np.log((dfr + ALPHA) / (nr + 2 * ALPHA))
        return np.abs(w) if kind == "abs" else w
    if kind == "deltaidf":
        return np.abs(np.log2(nf / (dff + 1.0)) - np.log2(nr / (dfr + 1.0)))
    if kind == "nb_ratio":
        pf = (dff + ALPHA) / (dff.sum() + ALPHA * len(dff)); pr = (dfr + ALPHA) / (dfr.sum() + ALPHA * len(dfr))
        return np.log(pf / pr)
    raise ValueError(kind)


def featurise(M, w):
    X = M.astype(np.float64).copy(); X.data = 1.0 + np.log(X.data)
    return normalize(X @ ssp.diags(w), norm="l2", axis=1)


rows, summary = [], {}
for ds in DS:
    df = pd.read_pickle(f"{BASE}/data/{ds}.pkl"); sp = np.load(f"{BASE}/results/{ds}/split.npz")
    X = np.array([t[:3000] for t in df.text], dtype=object); y = df.label.values
    tri, tei = sp["tri"], sp["tei"]; ytr, yte = y[tri], y[tei]
    v = CountVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000)
    Mtr = v.fit_transform(X[tri]); Mte = v.transform(X[tei])
    preds, accs = {}, {}
    for kind in ["signed", "abs", "deltaidf", "nb_ratio"]:
        w = weights(Mtr, ytr, kind)
        p = LinearSVC().fit(featurise(Mtr, w), ytr).predict(featurise(Mte, w))
        preds[kind] = p; accs[kind] = float((p == yte).mean())
    agree = {k: float((preds[k] == preds["signed"]).mean()) for k in preds}
    summary[ds] = dict(acc=accs, agreement_with_signed=agree)
    rows.append(dict(corpus=NICE[ds], **{k: round(100 * v_, 4) for k, v_ in accs.items()},
                     agree_abs=round(100 * agree["abs"], 2), agree_delta=round(100 * agree["deltaidf"], 2),
                     agree_nb=round(100 * agree["nb_ratio"], 2)))
    print(ds, {k: round(100 * v_, 4) for k, v_ in accs.items()}, "| same prediction as signed:", {k: round(100 * a, 2) for k, a in agree.items()})
t = pd.DataFrame(rows); t.to_csv(f"{OUT}/table.csv", index=False)
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
open(f"{OUT}/table.md", "w").write("Accuracy (%) of four supervised weightings inside one identical pipeline, and the percentage of test\n"
                                   "documents on which each gives the same prediction as the signed log-odds.\n\n" + t.to_markdown(index=False) + "\n")
print("\n" + open(f"{OUT}/table.md").read())
