"""Corpus statistics: documents, train/test sizes, fake rate, median and mean length in characters and
words, and the share of documents longer than the 3000-character truncation.
Writes results/dataset_stats.csv and results/dataset_stats.md."""
import os, numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for ds, nice in [("welfake_recon", "WELFake (recon.)"), ("megafake", "MegaFake"), ("isot", "ISOT"), ("kaggle", "Kaggle FN"), ("liar", "LIAR")]:
    df = pd.read_pickle(f"{BASE}/data/{ds}.pkl"); sp = np.load(f"{BASE}/results/{ds}/split.npz")
    L = df.text.str.len(); Wd = df.text.str.split().str.len()
    rows.append(dict(corpus=nice, docs=len(df), train=len(sp["tri"]), test=len(sp["tei"]), fake_rate=round(df.label.mean(), 3),
                     med_chars=int(L.median()), mean_chars=int(L.mean()), med_words=int(Wd.median()),
                     pct_over_3000=round(100 * (L > 3000).mean(), 1),
                     fake_med_words=int(Wd[df.label == 1].median()), real_med_words=int(Wd[df.label == 0].median())))
t = pd.DataFrame(rows); t.to_csv(f"{BASE}/results/dataset_stats.csv", index=False)
open(f"{BASE}/results/dataset_stats.md", "w").write(t.to_markdown(index=False) + "\n"); print(t.to_string(index=False))
