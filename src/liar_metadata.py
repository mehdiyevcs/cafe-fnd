"""LIAR speaker metadata as a fifth view, with and without leakage.

The LIAR-PLUS credit-history counts are aggregated over the whole dataset, test statements
included, so feeding them to the fusion inflates accuracy. This script measures three variants:

  meta_credit         the published credit-history counts (minus the current statement), leaky
  meta_full           the counts plus hashed party/speaker/subject/job/state/context, leaky
  meta_speaker_clean  speaker and party statistics recomputed from training folds only

Usage: python src/liar_metadata.py --liar DIR   (the LIAR-PLUS dataset/tsv directory)
Writes results/liar_meta/liar.json.
"""
import argparse, os, csv, json, warnings
from collections import defaultdict
import numpy as np, pandas as pd
import scipy.sparse as ssp
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import binom
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RES = f"{ROOT}/data", f"{ROOT}/results"
OUT = f"{RES}/liar_meta"; os.makedirs(OUT, exist_ok=True)
SEED = 42
COLS = ["col0", "id", "label6", "statement", "subject", "speaker", "job", "state",
        "party", "c_bt", "c_f", "c_ht", "c_mt", "c_pf", "context", "justification"]
VALID = {"pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"}
FAKE = {"pants-fire", "false", "barely-true"}
SELF_BUCKET = {"barely-true": "c_bt", "false": "c_f", "half-true": "c_ht", "mostly-true": "c_mt", "pants-fire": "c_pf"}
LABEL6 = ["barely-true", "false", "half-true", "mostly-true", "pants-fire", "true"]
VIEWS = ["sgd_char", "hgb_style", "svm_logodds", "cnb_word"]


def load_liar(p):
    rows = []
    with open(p, encoding="utf-8", errors="replace") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) < 4:
                continue
            rows.append(row[:16] + [""] * (16 - len(row[:16])))
    return pd.DataFrame(rows, columns=COLS)


def build(tsv):
    liar = pd.concat([load_liar(f"{tsv}/{x}") for x in ["train2.tsv", "val2.tsv", "test2.tsv"]], ignore_index=True)
    liar = liar[liar["label6"].isin(VALID)].reset_index(drop=True)
    liar["label"] = liar["label6"].isin(FAKE).astype(int)
    liar["text"] = liar["statement"].fillna("").astype(str).str.strip()
    liar = liar[liar["text"].str.len() > 0]
    liar = liar.drop_duplicates(subset=["text"]).reset_index(drop=True)
    ref = pd.read_pickle(f"{DATA}/liar.pkl").reset_index(drop=True)
    assert len(ref) == len(liar) and (ref["text"].values == liar["text"].values).all(), "row order differs from data/liar.pkl"
    assert (ref["label"].values == liar["label"].values).all()
    return liar


def credit_features(df):
    cc = ["c_bt", "c_f", "c_ht", "c_mt", "c_pf"]
    M = df[cc].apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(np.float64)
    for i, lab in enumerate(df["label6"].values):
        b = SELF_BUCKET.get(lab)
        if b is not None:
            j = cc.index(b); M[i, j] = max(M[i, j] - 1.0, 0.0)
    total = M.sum(1, keepdims=True)
    hist_fake = M[:, [0, 1, 4]].sum(1, keepdims=True) / (total + 1.0)
    return np.hstack([M, total, hist_fake])


def cat_matrix(df):
    s = (df["party"].fillna("") + " spk_" + df["speaker"].fillna("") + " " + df["subject"].fillna("")
         + " job_" + df["job"].fillna("") + " st_" + df["state"].fillna("") + " ctx_" + df["context"].fillna(""))
    return HashingVectorizer(n_features=2 ** 15, alternate_sign=False, norm="l2").transform(s)


def speaker_features(df, train_pos, target_pos, y, alpha=5.0):
    """Speaker and party statistics from train_pos labels only; unseen speakers get the training prior."""
    prior = float(y[train_pos].mean())
    spk = df["speaker"].values; party = df["party"].values; lab6 = df["label6"].values
    s_tot = defaultdict(float); s_fake = defaultdict(float); s_lab = defaultdict(lambda: np.zeros(6))
    p_tot = defaultdict(float); p_fake = defaultdict(float)
    for i in train_pos:
        s_tot[spk[i]] += 1; s_fake[spk[i]] += y[i]; s_lab[spk[i]][LABEL6.index(lab6[i])] += 1
        p_tot[party[i]] += 1; p_fake[party[i]] += y[i]
    rows = []
    for i in target_pos:
        st = s_tot.get(spk[i], 0.0); sf = s_fake.get(spk[i], 0.0)
        lab_rates = (s_lab[spk[i]] / st) if st > 0 else np.full(6, np.nan)
        pt = p_tot.get(party[i], 0.0); pf = p_fake.get(party[i], 0.0)
        rows.append([st, (sf + alpha * prior) / (st + alpha), *lab_rates, pt, (pf + alpha * prior) / (pt + alpha)])
    return np.asarray(rows, dtype=np.float64)


def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)


def speaker_view(df, tri, tei, ytr, y):
    skf = StratifiedKFold(3, shuffle=True, random_state=SEED); oof = np.zeros(len(ytr))
    for tr, va in skf.split(np.arange(len(ytr)), ytr):
        c = hgb().fit(speaker_features(df, tri[tr], tri[tr], y), ytr[tr])
        oof[va] = c.predict_proba(speaker_features(df, tri[tr], tri[va], y))[:, 1]
    c = hgb().fit(speaker_features(df, tri, tri, y), ytr)
    return oof, c.predict_proba(speaker_features(df, tri, tei, y))[:, 1]


def leaky_view(dense_tr, dense_te, sp_tr, sp_te, ytr, kind):
    skf = StratifiedKFold(3, shuffle=True, random_state=SEED); oof = np.zeros(len(ytr))

    def fit_predict(dtr, ytrain, dva, str_=None, sva=None):
        if kind == "credit":
            sc = StandardScaler().fit(dtr)
            return hgb().fit(sc.transform(dtr), ytrain).predict_proba(sc.transform(dva))[:, 1]
        sc = StandardScaler(with_mean=False)
        Xt = ssp.hstack([ssp.csr_matrix(sc.fit_transform(dtr)), str_]).tocsr()
        Xv = ssp.hstack([ssp.csr_matrix(sc.transform(dva)), sva]).tocsr()
        return LogisticRegression(C=2, max_iter=1000).fit(Xt, ytrain).predict_proba(Xv)[:, 1]

    for tr, va in skf.split(np.arange(len(ytr)), ytr):
        oof[va] = fit_predict(dense_tr[tr], ytr[tr], dense_tr[va],
                              sp_tr[tr] if sp_tr is not None else None, sp_tr[va] if sp_tr is not None else None)
    return oof, fit_predict(dense_tr, ytr, dense_te, sp_tr, sp_te)


def stack(oof_cols, tst_cols, ytr):
    meta = LogisticRegression(max_iter=1000).fit(np.column_stack(oof_cols), ytr)
    return meta.predict(np.column_stack(tst_cols))


def mcnemar(y, a, b):
    a_ok, b_ok = (a == y), (b == y)
    n01 = int(np.sum(a_ok & ~b_ok)); n10 = int(np.sum(~a_ok & b_ok)); n = n01 + n10
    return 1.0 if n == 0 else float(min(2 * binom.cdf(min(n01, n10), n, 0.5), 1.0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--liar", required=True)
    df = build(ap.parse_args().liar)
    y = df["label"].to_numpy()
    sp = np.load(f"{RES}/liar/split.npz"); tri, tei = sp["tri"], sp["tei"]
    ytr, yte = y[tri], y[tei]
    cred = credit_features(df); cat = cat_matrix(df)
    oof4 = [np.load(f"{RES}/liar/cafe_{v}.npz")["oof"] for v in VIEWS]
    tst4 = [np.load(f"{RES}/liar/cafe_{v}.npz")["test"] for v in VIEWS]
    pred_text = np.load(f"{RES}/liar/pred_CAFE-FND.npy")
    text_acc = float(accuracy_score(yte, pred_text))
    out = {"n_test": len(yte), "text_only_acc": text_acc}
    print(f"LIAR n_test={len(yte)}  text-only CAFE-FND={text_acc:.4f}")

    def report(label, oof, test):
        standalone = float(accuracy_score(yte, (test >= 0.5).astype(int)))
        pred5 = stack(oof4 + [oof], tst4 + [test], ytr); acc5 = float(accuracy_score(yte, pred5))
        out.setdefault("views", {})[label] = dict(standalone=standalone, fusion_acc=acc5,
                                                 macro_f1=float(f1_score(yte, pred5, average="macro")),
                                                 delta_vs_text=acc5 - text_acc, mcnemar_p_vs_text=mcnemar(yte, pred5, pred_text))
        print(f"  {label:20s} standalone={standalone:.4f} fusion={acc5:.4f} delta={acc5 - text_acc:+.4f}")

    oof, test = leaky_view(cred[tri], cred[tei], None, None, ytr, "credit"); report("meta_credit", oof, test)
    oof, test = leaky_view(cred[tri], cred[tei], cat[tri], cat[tei], ytr, "full"); report("meta_full", oof, test)
    oof, test = speaker_view(df, tri, tei, ytr, y); report("meta_speaker_clean", oof, test)
    json.dump(out, open(f"{OUT}/liar.json", "w"), indent=2)


if __name__ == "__main__":
    main()
