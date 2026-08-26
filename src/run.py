"""Resumable experiment driver: baselines, the four CAFE-FND views and the meta-learner for one corpus.

Usage: python src/run.py <corpus> [--seed 42] [--budget SECS] [--cap] [--dispersion]

  <corpus>      name of data/<corpus>.pkl. A name ending in _clean reuses the split of its
                parent corpus (same row order).
  --seed        seed of the stratified 80/20 split (42 is the canonical one). Other seeds
                write to results/<corpus>_s<seed>/.
  --budget      time budget per call in seconds. Re-invoke until the script prints ALL_DONE.
  --cap         train the random forest on at most 20k and the voting ensemble on at most 12k
                training documents (a cheaper protocol; the paper uses the full training set).
  --dispersion  add mean, standard deviation and entropy of the view probabilities to the
                meta-learner input (a variant reported as a negative result).

Every document is truncated to its first 3000 characters; the character view uses the first
800 or 1200 characters depending on corpus size. Each unit of work (a baseline, a view, the
meta-learner) is cached under results/<corpus>/ so an interrupted run continues where it stopped.
"""
import argparse
import sys, os, json, time, warnings
import numpy as np, pandas as pd
import scipy.sparse as ssp
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer, CountVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier, SGDClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.ensemble import (RandomForestClassifier, VotingClassifier, BaggingClassifier,
                              AdaBoostClassifier, HistGradientBoostingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer, normalize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scipy.stats import binom
warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE + "/src")
from cafe_fnd import StylometricFeatures

_ap = argparse.ArgumentParser()
_ap.add_argument("dataset"); _ap.add_argument("--seed", type=int, default=42)
_ap.add_argument("--budget", type=float, default=1e12); _ap.add_argument("--cap", action="store_true")
_ap.add_argument("--dispersion", action="store_true")
_ap.add_argument("--tag", default=None, help="override the results sub-directory name")
_a = _ap.parse_args()
DATA = BASE + "/data"; SEED = _a.seed; DS = _a.dataset; BUDGET = _a.budget
USE_CAP = _a.cap; USE_DISP = _a.dispersion
TAG = _a.tag or (DS if SEED == 42 else f"{DS}_s{SEED}")
RD = f"{BASE}/results/{TAG}"; os.makedirs(RD, exist_ok=True)
START = time.time()
def over(): return time.time() - START > BUDGET
def tfidf(maxf=40000): return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=maxf, sublinear_tf=True)
def metrics(y, p):
    return dict(accuracy=accuracy_score(y, p),
                precision=precision_score(y, p, pos_label=1, zero_division=0),
                recall=recall_score(y, p, pos_label=1, zero_division=0),
                f1=f1_score(y, p, pos_label=1, zero_division=0),
                macro_f1=f1_score(y, p, average="macro"))
class _Shift(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): self.min_ = X.min(axis=0); return self
    def transform(self, X): return X - self.min_ + 1e-6

df = pd.read_pickle(f"{DATA}/{DS}.pkl")
X = np.array([t[:3000] for t in df["text"].tolist()], dtype=object); y = df["label"].to_numpy()
idxf = f"{RD}/split.npz"
if not os.path.exists(idxf) and DS.endswith("_clean"):
    parent = f"{BASE}/results/{TAG.replace('_clean', '')}/split.npz"
    if os.path.exists(parent):
        import shutil; shutil.copy(parent, idxf)
if not os.path.exists(idxf):
    tri, tei = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=SEED)
    np.savez(idxf, tri=tri, tei=tei)
s_ = np.load(idxf); tri, tei = s_["tri"], s_["tei"]
Xtr, Xte, ytr, yte = X[tri], X[tei], y[tri], y[tei]

def save_base(name, model, cap=None):
    if os.path.exists(f"{RD}/base_{name}.json"): return False
    t = time.time()
    if cap and len(Xtr) > cap:
        rng = np.random.RandomState(SEED)
        idx = np.hstack([rng.choice(np.where(ytr == c)[0], int(cap * (ytr == c).mean()), replace=False)
                         for c in np.unique(ytr)])
        model.fit(Xtr[idx], ytr[idx])
    else:
        model.fit(Xtr, ytr)
    p = model.predict(Xte)
    m = metrics(yte, p); m["secs"] = round(time.time() - t, 1)
    np.save(f"{RD}/pred_{name}.npy", p); json.dump(m, open(f"{RD}/base_{name}.json", "w"))
    print(f"[{DS}] base {name}: acc={m['accuracy']:.4f} f1={m['f1']:.4f} {m['secs']}s", flush=True)
    return True

def voting():
    return Pipeline([("v", tfidf(40000)), ("s", TruncatedSVD(100, random_state=0)),
                     ("n", Normalizer()), ("shift", _Shift()),
                     ("c", VotingClassifier(estimators=[
                         ("svm", LinearSVC()),
                         ("dt", DecisionTreeClassifier(max_depth=30, random_state=0)),
                         ("nb", MultinomialNB()),
                         ("bag", BaggingClassifier(n_estimators=15, random_state=0)),
                         ("ada", AdaBoostClassifier(n_estimators=40, random_state=0)),
                         ("knn", KNeighborsClassifier(n_neighbors=7))], voting="hard"))])

class _NBSVMWeights(BaseEstimator, TransformerMixin):
    """Log-count ratio on binarized presence features (Wang and Manning, 2012)."""
    def __init__(self, alpha=1.0): self.alpha = alpha
    def fit(self, X, y):
        pres = (X > 0).astype(np.float64); y = np.asarray(y)
        dff = np.asarray(pres[y == 1].sum(0)).ravel() + self.alpha
        dfr = np.asarray(pres[y == 0].sum(0)).ravel() + self.alpha
        self.r_ = np.log((dff / dff.sum()) / (dfr / dfr.sum())); return self
    def transform(self, X): return (X > 0).astype(np.float64) @ ssp.diags(self.r_)

class _DeltaIDFWeights(BaseEstimator, TransformerMixin):
    """Delta TF-IDF: tf x (idf_fake - idf_real) (Martineau and Finin, 2009)."""
    def fit(self, X, y):
        pres = (X > 0).astype(np.float64); y = np.asarray(y)
        nf = max(int((y == 1).sum()), 1); nr = max(int((y == 0).sum()), 1)
        dff = np.asarray(pres[y == 1].sum(0)).ravel(); dfr = np.asarray(pres[y == 0].sum(0)).ravel()
        self.d_ = np.log2(nf / (dff + 1.0)) - np.log2(nr / (dfr + 1.0)); return self
    def transform(self, X): return X.astype(np.float64) @ ssp.diags(self.d_)

def _counts(maxf=60000): return CountVectorizer(ngram_range=(1, 2), min_df=3, max_features=maxf)
BASELINES = {
    "TFIDF_LinearSVM": lambda: Pipeline([("v", tfidf()), ("c", LinearSVC())]),
    "NBSVM": lambda: Pipeline([("v", _counts()), ("w", _NBSVMWeights()), ("c", LinearSVC())]),
    "DeltaTFIDF": lambda: Pipeline([("v", _counts()), ("w", _DeltaIDFWeights()), ("c", LinearSVC())]),
    "TFIDF_LogReg": lambda: Pipeline([("v", tfidf()), ("c", LogisticRegression(C=4, max_iter=1000))]),
    "TFIDF_ComplementNB": lambda: Pipeline([("v", tfidf()), ("c", ComplementNB())]),
    "TFIDF_PassiveAggressive": lambda: Pipeline([("v", tfidf()), ("c", PassiveAggressiveClassifier(max_iter=50, random_state=0))]),
    "TFIDF_RandomForest": lambda: Pipeline([("v", tfidf(20000)), ("c", RandomForestClassifier(n_estimators=80, n_jobs=8, random_state=0))]),
    "VotingEnsemble_Verma": voting,
}

VIEWS = ["sgd_char", "hgb_style", "svm_logodds", "cnb_word"]

def build_vec(name):
    """Vectorize one view once and cache the train/test matrices."""
    if os.path.exists(f"{RD}/vec_{name}.done"): return False
    t = time.time()
    if name == "sgd_char":
        big = len(Xtr) > 30000
        ng = (3, 4) if big else (3, 5); nf = 2**17 if big else 2**18; lim = 800 if big else 1200
        v = HashingVectorizer(analyzer="char_wb", ngram_range=ng, n_features=nf, alternate_sign=False)
        Mtr = v.transform([x[:lim] for x in Xtr]); Mte = v.transform([x[:lim] for x in Xte])
        ssp.save_npz(f"{RD}/vec_{name}_tr.npz", Mtr); ssp.save_npz(f"{RD}/vec_{name}_te.npz", Mte)
    elif name == "svm_logodds":
        v = CountVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000)
        Mtr = v.fit_transform(Xtr); Mte = v.transform(Xte)
        ssp.save_npz(f"{RD}/vec_{name}_tr.npz", Mtr); ssp.save_npz(f"{RD}/vec_{name}_te.npz", Mte)
    elif name == "cnb_word":
        v = tfidf(60000)
        Mtr = v.fit_transform(Xtr); Mte = v.transform(Xte)
        ssp.save_npz(f"{RD}/vec_{name}_tr.npz", Mtr); ssp.save_npz(f"{RD}/vec_{name}_te.npz", Mte)
    elif name == "hgb_style":
        Mtr = StylometricFeatures().transform(Xtr); Mte = StylometricFeatures().transform(Xte)
        np.save(f"{RD}/vecd_{name}_tr.npy", Mtr); np.save(f"{RD}/vecd_{name}_te.npy", Mte)
    open(f"{RD}/vec_{name}.done", "w").close()
    print(f"[{DS}] vec {name}: {round(time.time() - t, 1)}s", flush=True)
    return True

def _load_vec(name):
    if name == "hgb_style":
        return np.load(f"{RD}/vecd_{name}_tr.npy"), np.load(f"{RD}/vecd_{name}_te.npy")
    return ssp.load_npz(f"{RD}/vec_{name}_tr.npz"), ssp.load_npz(f"{RD}/vec_{name}_te.npz")

def _logodds_weights(counts, yfold, alpha=1.0):
    pres = (counts > 0).astype(np.float64)
    nf = max((yfold == 1).sum(), 1); nr = max((yfold == 0).sum(), 1)
    dff = np.asarray(pres[yfold == 1].sum(0)).ravel()
    dfr = np.asarray(pres[yfold == 0].sum(0)).ravel()
    pf = (dff + alpha) / (nf + 2 * alpha); pr = (dfr + alpha) / (nr + 2 * alpha)
    return np.log(pf / pr)

def _apply_tfn(M, w):
    """Sublinear tf times the supervised weight, rows L2-normalised."""
    X = M.astype(np.float64).copy(); X.data = 1.0 + np.log(X.data)
    return normalize(X @ ssp.diags(w), norm="l2", axis=1)

def view(name):
    """Out-of-fold probabilities on the training set (3 folds) and test probabilities after a refit."""
    if os.path.exists(f"{RD}/cafe_{name}.npz"): return False
    if not os.path.exists(f"{RD}/vec_{name}.done"): return build_vec(name)
    t = time.time()
    Mtr, Mte = _load_vec(name)
    skf = StratifiedKFold(3, shuffle=True, random_state=SEED)
    oof = np.zeros(len(ytr))
    def clf():
        return {"sgd_char": SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=25, random_state=0),
                "svm_logodds": CalibratedClassifierCV(LinearSVC(), method="sigmoid", cv=3),
                "cnb_word": ComplementNB(),
                "hgb_style": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)}[name]
    if name == "svm_logodds":
        for trf, vaf in skf.split(np.arange(len(ytr)), ytr):
            w = _logodds_weights(Mtr[trf], ytr[trf])
            c = clf().fit(_apply_tfn(Mtr[trf], w), ytr[trf])
            oof[vaf] = c.predict_proba(_apply_tfn(Mtr[vaf], w))[:, 1]
        w = _logodds_weights(Mtr, ytr)
        full = clf().fit(_apply_tfn(Mtr, w), ytr); test = full.predict_proba(_apply_tfn(Mte, w))[:, 1]
    else:
        for trf, vaf in skf.split(np.arange(len(ytr)), ytr):
            c = clf().fit(Mtr[trf], ytr[trf]); oof[vaf] = c.predict_proba(Mtr[vaf])[:, 1]
        full = clf().fit(Mtr, ytr); test = full.predict_proba(Mte)[:, 1]
    np.savez(f"{RD}/cafe_{name}.npz", oof=oof, test=test)
    print(f"[{DS}] view {name}: {round(time.time() - t, 1)}s", flush=True)
    return True

def _disp(p):
    mean = p.mean(1, keepdims=True); std = p.std(1, keepdims=True); eps = 1e-9
    ent = -(mean * np.log(mean + eps) + (1 - mean) * np.log(1 - mean + eps))
    return np.hstack([mean, std, ent])

def meta_feats(p):
    return np.hstack([p, _disp(p)]) if USE_DISP else p

def compute_meta():
    if os.path.exists(f"{RD}/base_CAFE-FND.json"): return False
    if not all(os.path.exists(f"{RD}/cafe_{n}.npz") for n in VIEWS): return False
    oof = np.column_stack([np.load(f"{RD}/cafe_{n}.npz")["oof"] for n in VIEWS])
    tst = np.column_stack([np.load(f"{RD}/cafe_{n}.npz")["test"] for n in VIEWS])
    meta = LogisticRegression(max_iter=1000).fit(meta_feats(oof), ytr)
    p = meta.predict(meta_feats(tst)); m = metrics(yte, p)
    np.save(f"{RD}/pred_CAFE-FND.npy", p); json.dump(m, open(f"{RD}/base_CAFE-FND.json", "w"))
    # the other meta-learner variant, kept for the comparison of combination rules
    alt = np.hstack([oof, _disp(oof)]) if not USE_DISP else oof
    alt_t = np.hstack([tst, _disp(tst)]) if not USE_DISP else tst
    p2 = LogisticRegression(max_iter=1000).fit(alt, ytr).predict(alt_t)
    tagv = "withDisp" if not USE_DISP else "noDisp"
    json.dump(metrics(yte, p2), open(f"{RD}/base_CAFE-FND-{tagv}.json", "w"))
    print(f"[{DS}] CAFE-FND: acc={m['accuracy']:.4f} f1={m['f1']:.4f}", flush=True)
    return True

def finalize():
    needed = list(BASELINES) + ["CAFE-FND"]
    if not all(os.path.exists(f"{RD}/base_{n}.json") for n in needed): return False
    def disp(n): return n.replace("_", "+", 1) if n.startswith("TFIDF") else n
    models = {disp(n): json.load(open(f"{RD}/base_{n}.json")) for n in needed}
    for tagv, lab in (("noDisp", "CAFE-FND (no dispersion)"), ("withDisp", "CAFE-FND (with dispersion)")):
        if os.path.exists(f"{RD}/base_CAFE-FND-{tagv}.json"):
            models[lab] = json.load(open(f"{RD}/base_CAFE-FND-{tagv}.json"))
    base_only = {k: v for k, v in models.items() if not k.startswith("CAFE-FND")}
    best = max(base_only, key=lambda k: base_only[k]["accuracy"])
    bf = [n for n in needed if disp(n) == best][0]
    a = np.load(f"{RD}/pred_CAFE-FND.npy"); b = np.load(f"{RD}/pred_{bf}.npy")
    a_ok = a == yte; b_ok = b == yte
    n01 = int(np.sum(a_ok & ~b_ok)); n10 = int(np.sum(~a_ok & b_ok)); n = n01 + n10
    pval = 1.0 if n == 0 else float(min(2 * binom.cdf(min(n01, n10), n, 0.5), 1.0))
    out = {"dataset": DS, "seed": SEED, "cap": USE_CAP, "dispersion": USE_DISP,
           "n_total": len(X), "n_train": len(Xtr), "n_test": len(Xte),
           "fake_rate": float(np.mean(y)), "models": models, "best_baseline": best,
           "delta_acc_vs_best": models["CAFE-FND"]["accuracy"] - base_only[best]["accuracy"],
           "mcnemar": {"vs": best, "p_value": pval, "cafe_right_base_wrong": n01, "base_right_cafe_wrong": n10}}
    json.dump(out, open(f"{BASE}/results/{TAG}.json", "w"), indent=2)
    print(f"[{DS}] FINAL best={best} delta={out['delta_acc_vs_best']:+.4f} p={pval:.2e}", flush=True)
    return True

did = 0
for name, mk in BASELINES.items():
    if over(): break
    cap = None
    if USE_CAP: cap = 12000 if name == "VotingEnsemble_Verma" else (20000 if name == "TFIDF_RandomForest" else None)
    if save_base(name, mk(), cap=cap): did += 1
for n in VIEWS:
    if over(): break
    if view(n): did += 1
if not over(): compute_meta()
if not over() and finalize(): print("ALL_DONE", flush=True)
print(f"[{DS}] call done units={did} elapsed={time.time() - START:.0f}s", flush=True)
