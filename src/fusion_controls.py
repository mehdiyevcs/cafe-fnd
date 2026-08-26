"""Combination rules on the same four view probabilities (results/<corpus>/cafe_<view>.npz):

  single_best    best single view, chosen by out-of-fold accuracy on the training set
  mean           equal-weight average, threshold 0.5
  soft_vote_cal  each view Platt-calibrated on its out-of-fold probabilities, then averaged
  majority       hard majority vote (2-2 ties broken by the mean rule)
  static_global  one logistic weight vector fitted once on the pooled out-of-fold data of all corpora
  stack4         logistic regression on the four probabilities (CAFE-FND)
  stack7         the four probabilities plus their mean, standard deviation and entropy

Also reports the standardised stack4 coefficients per corpus and the leave-one-view-out
differences with McNemar p-values. Writes results/fusion_controls/{summary.json, table.csv, table.md}.
"""
import os, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from scipy.stats import binom
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIEWS = ["sgd_char", "hgb_style", "svm_logodds", "cnb_word"]
NICE = {"sgd_char": "Character", "hgb_style": "Stylometric", "svm_logodds": "Log-odds", "cnb_word": "Generative"}
DS = ["welfake_recon", "megafake", "isot", "kaggle", "liar"]
RULES = ["single_best", "mean", "soft_vote_cal", "majority", "static_global", "stack4", "stack7"]
OUT = f"{BASE}/results/fusion_controls"; os.makedirs(OUT, exist_ok=True)


def mcnemar(a, b, y):
    a_ok, b_ok = a == y, b == y
    n01 = int((a_ok & ~b_ok).sum()); n10 = int((~a_ok & b_ok).sum()); n = n01 + n10
    return 1.0 if n == 0 else float(min(2 * binom.cdf(min(n01, n10), n, 0.5), 1.0))


def ece(p, y, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1); e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def disp(p):
    m = p.mean(1, keepdims=True); s = p.std(1, keepdims=True); eps = 1e-9
    H = -(m * np.log(m + eps) + (1 - m) * np.log(1 - m + eps)); return np.hstack([m, s, H])


def load(ds):
    rd = f"{BASE}/results/{ds}"; sp = np.load(f"{rd}/split.npz")
    y = pd.read_pickle(f"{BASE}/data/{ds}.pkl")["label"].values
    oof = np.column_stack([np.load(f"{rd}/cafe_{v}.npz")["oof"] for v in VIEWS])
    tst = np.column_stack([np.load(f"{rd}/cafe_{v}.npz")["test"] for v in VIEWS])
    return oof, tst, y[sp["tri"]], y[sp["tei"]]


data = {ds: load(ds) for ds in DS}
static = LogisticRegression(max_iter=1000).fit(np.vstack([data[d][0] for d in DS]), np.hstack([data[d][2] for d in DS]))

summary, rows = {}, []
for ds in DS:
    oof, tst, ytr, yte = data[ds]; res = {}; preds = {}; probs = {}
    bi = int(np.argmax([((oof[:, i] > 0.5) == ytr).mean() for i in range(4)]))
    probs["single_best"] = tst[:, bi]
    probs["mean"] = tst.mean(1)
    cal = [LogisticRegression(max_iter=1000).fit(oof[:, [i]], ytr) for i in range(4)]
    probs["soft_vote_cal"] = np.column_stack([c.predict_proba(tst[:, [i]])[:, 1] for i, c in enumerate(cal)]).mean(1)
    votes = (tst > 0.5).sum(1); probs["majority"] = votes / 4.0
    probs["static_global"] = static.predict_proba(tst)[:, 1]
    m4 = LogisticRegression(max_iter=1000).fit(oof, ytr); probs["stack4"] = m4.predict_proba(tst)[:, 1]
    m7 = LogisticRegression(max_iter=1000).fit(np.hstack([oof, disp(oof)]), ytr)
    probs["stack7"] = m7.predict_proba(np.hstack([tst, disp(tst)]))[:, 1]
    for k in RULES: preds[k] = (probs[k] > 0.5).astype(int)
    preds["majority"] = np.where(votes > 2, 1, np.where(votes < 2, 0, preds["mean"]))
    for k in RULES:
        res[k] = dict(acc=float((preds[k] == yte).mean()), macro_f1=float(f1_score(yte, preds[k], average="macro")),
                      ece=ece(probs[k], yte), p_vs_stack4=mcnemar(preds["stack4"], preds[k], yte),
                      p_vs_stack7=mcnemar(preds["stack7"], preds[k], yte))
        rows.append(dict(corpus=ds, rule=k, **res[k]))
    res["single_best_view"] = NICE[VIEWS[bi]]
    res["stack4_coef_std"] = {NICE[v]: float(c * s) for v, c, s in zip(VIEWS, m4.coef_[0], oof.std(0))}
    res["stack4_coef_raw"] = {NICE[v]: float(c) for v, c in zip(VIEWS, m4.coef_[0])}
    res["stack4_intercept"] = float(m4.intercept_[0])
    loo = {}
    for i, v in enumerate(VIEWS):
        keep = [j for j in range(4) if j != i]
        pp = LogisticRegression(max_iter=1000).fit(oof[:, keep], ytr).predict(tst[:, keep])
        loo[NICE[v]] = dict(delta_pts=float(100 * (res["stack4"]["acc"] - (pp == yte).mean())), p=mcnemar(preds["stack4"], pp, yte))
    res["loo_stack4"] = loo
    res["stack4_vs_stack7_agree"] = float((preds["stack4"] == preds["stack7"]).mean())
    summary[ds] = res
    np.save(f"{OUT}/pred_stack4_{ds}.npy", preds["stack4"])
    print(ds, {k: round(res[k]["acc"] * 100, 2) for k in RULES}, "best view:", res["single_best_view"])

json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/table.csv", index=False)


def piv(col, fmt):
    return df.pivot(index="rule", columns="corpus", values=col).loc[RULES, DS].map(fmt).to_markdown()


with open(f"{OUT}/table.md", "w") as f:
    f.write("## Accuracy (%)\n\n" + piv("acc", lambda x: f"{100 * x:.2f}")
            + "\n\n## McNemar p vs stack4\n\n" + piv("p_vs_stack4", lambda x: f"{x:.2g}")
            + "\n\n## ECE (15 bins)\n\n" + piv("ece", lambda x: f"{x:.3f}")
            + "\n\n## Macro-F1 (%)\n\n" + piv("macro_f1", lambda x: f"{100 * x:.2f}")
            + "\n\n## Standardised stack4 coefficients\n\n" + pd.DataFrame({d: summary[d]["stack4_coef_std"] for d in DS}).round(2).to_markdown()
            + "\n\n## Leave-one-view-out on stack4: delta (points) / McNemar p\n\n"
            + pd.DataFrame({d: {k: f"{v['delta_pts']:+.2f} (p={v['p']:.2g})" for k, v in summary[d]["loo_stack4"].items()} for d in DS}).to_markdown()
            + "\n\nstack4 vs stack7 prediction agreement: " + ", ".join(f"{d}={summary[d]['stack4_vs_stack7_agree']:.4f}" for d in DS) + "\n")
print(open(f"{OUT}/table.md").read())
