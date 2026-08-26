"""Source-cue audit. For each corpus, the most class-indicative unigrams by smoothed log-odds of
presence (training split only) and the prevalence of known source/format patterns per class.
Writes results/artifact_audit/<corpus>_top_tokens.csv, regex_prevalence.csv and summary.md."""
import os, re, numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{BASE}/results/artifact_audit"; os.makedirs(OUT, exist_ok=True)
PATTERNS = {
    "dateline_reuters": r"\(reuters\)", "reuters_any": r"\breuters\b", "dateline_caps_dash": r"^[A-Z][A-Z .,/]{2,40}\s[-–—]\s",
    "url": r"https?://\S+|www\.\S+", "twitter_pic": r"pic\.twitter\.com", "handle": r"(?<!\w)@\w{2,}",
    "getty": r"getty images?", "featured_image": r"featured image", "screengrab|screenshot": r"screengrab|screenshot",
    "image_credit_via": r"\bimage\b.{0,20}\bvia\b|\bvia\b.{0,20}\bimage\b", "read_more": r"read more", "click_here": r"click here",
    "21st_century_wire|infowars|breitbart": r"21st century wire|infowars|breitbart",
    "said_on_weekday": r"said on (monday|tuesday|wednesday|thursday|friday|saturday|sunday)",
    "video_tag": r"\[video\]|\(video\)", "email": r"[\w.]+@[\w.]+\.\w+",
}
if __name__ == "__main__":
    rows = []
    for ds in ["welfake_recon", "isot", "kaggle", "megafake", "liar"]:
        df = pd.read_pickle(f"{BASE}/data/{ds}.pkl"); sp = np.load(f"{BASE}/results/{ds}/split.npz")
        tr = df.iloc[sp["tri"]]; X = [t[:3000] for t in tr.text]; y = tr.label.values
        cv = CountVectorizer(min_df=20, binary=True, token_pattern=r"(?u)\b\w+\b"); M = cv.fit_transform(X)
        nf, nr = (y == 1).sum(), (y == 0).sum()
        dff = np.asarray(M[y == 1].sum(0)).ravel(); dfr = np.asarray(M[y == 0].sum(0)).ravel()
        lo = np.log((dff + 1) / (nf + 2)) - np.log((dfr + 1) / (nr + 2))
        voc = np.array(cv.get_feature_names_out())
        top = pd.DataFrame({"token": voc, "logodds": lo, "df_fake": dff, "df_real": dfr,
                            "df_fake_pct": 100 * dff / nf, "df_real_pct": 100 * dfr / nr})
        top = top[(top.df_fake + top.df_real) >= 0.01 * len(y)]
        top.reindex(top.logodds.abs().sort_values(ascending=False).index).head(200).to_csv(f"{OUT}/{ds}_top_tokens.csv", index=False)
        lowered = [t.lower() for t in X]
        for name, pat in PATTERNS.items():
            r = re.compile(pat, re.I | re.M); hit = np.array([bool(r.search(t)) for t in lowered])
            rows.append(dict(corpus=ds, pattern=name, pct_fake=100 * hit[y == 1].mean(), pct_real=100 * hit[y == 0].mean()))
        print(ds, "real-indicative:", list(top.sort_values("logodds").token.head(15)),
              "\n   fake-indicative:", list(top.sort_values("logodds", ascending=False).token.head(15)))
    pd.DataFrame(rows).to_csv(f"{OUT}/regex_prevalence.csv", index=False)
    piv = pd.DataFrame(rows).pivot(index="pattern", columns="corpus", values=["pct_fake", "pct_real"]).round(1)
    open(f"{OUT}/summary.md", "w").write("Prevalence of source/format patterns (% of training documents), fake vs real\n\n" + piv.to_markdown() + "\n")
    print(piv.to_string())
