"""The most class-indicative terms of the log-odds view per corpus, computed on the training split.
The artifact-controlled corpora are used for WELFake, ISOT and Kaggle, where the original top terms are
the source cues. Writes results/top_terms/{table.csv, table.md}."""
import os, numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{BASE}/results/top_terms"; os.makedirs(OUT, exist_ok=True)
CORP = [("welfake_recon_clean", "WELFake (cleaned)"), ("isot_clean", "ISOT (cleaned)"), ("kaggle_clean", "Kaggle (cleaned)"),
        ("megafake", "MegaFake"), ("liar", "LIAR")]
K, ALPHA = 6, 1.0
rows = []
for ds, nice in CORP:
    df = pd.read_pickle(f"{BASE}/data/{ds}.pkl")
    sp = np.load(f"{BASE}/results/{ds.replace('_clean', '')}/split.npz")
    tr = df.iloc[sp["tri"]]; X = [t[:3000] for t in tr.text]; y = tr.label.values
    cv = CountVectorizer(min_df=20, binary=True, token_pattern=r"(?u)\b[a-z][a-z']{2,}\b", lowercase=True)
    M = cv.fit_transform(X); voc = np.array(cv.get_feature_names_out())
    nf, nr = int((y == 1).sum()), int((y == 0).sum())
    dff = np.asarray(M[y == 1].sum(0)).ravel(); dfr = np.asarray(M[y == 0].sum(0)).ravel()
    w = np.log((dff + ALPHA) / (nf + 2 * ALPHA)) - np.log((dfr + ALPHA) / (nr + 2 * ALPHA))
    idx = np.where((dff + dfr) >= 0.01 * len(y))[0]
    fake = idx[np.argsort(-w[idx])][:K]; real = idx[np.argsort(w[idx])][:K]
    rows.append(dict(corpus=nice, fake_terms=", ".join(f"{voc[i]} ({w[i]:+.2f})" for i in fake),
                     real_terms=", ".join(f"{voc[i]} ({w[i]:+.2f})" for i in real)))
    print(f"{nice:20s} fake: {', '.join(voc[i] for i in fake)}\n{'':20s} real: {', '.join(voc[i] for i in real)}")
t = pd.DataFrame(rows); t.to_csv(f"{OUT}/table.csv", index=False)
open(f"{OUT}/table.md", "w").write(t.to_markdown(index=False) + "\n")
