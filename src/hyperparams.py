"""Configuration of every model, read from the pipeline objects in run.py (non-default settings only).
Writes results/hyperparams.md and results/hyperparams.json."""
import os, sys, json, sklearn, numpy, scipy, pandas
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{BASE}/src")
sys.argv = ["run.py", "liar"]
import run as R
from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import HistGradientBoostingClassifier


def describe(est):
    p = est.get_params(deep=False); cls = type(est).__name__
    keep = {k: v for k, v in p.items() if not hasattr(v, "get_params")
            and k not in ("verbose", "n_jobs", "copy_X", "warm_start", "memory", "steps", "estimators", "transformers")}
    try: dflt = type(est)().get_params(deep=False)
    except TypeError: dflt = {}
    return cls, {k: v for k, v in keep.items() if dflt.get(k, object()) != v}


rows = []


def walk(name, est, stage=""):
    if hasattr(est, "steps"):
        for sname, sub in est.steps: walk(name, sub, sname)
    elif hasattr(est, "estimators") and isinstance(est.estimators, list):
        cls, nd = describe(est); rows.append((name, stage, cls, nd))
        for sname, sub in est.estimators: walk(name, sub, f"{stage}/{sname}")
    else:
        cls, nd = describe(est); rows.append((name, stage, cls, nd))
        if hasattr(est, "estimator") and hasattr(est.estimator, "get_params"): walk(name, est.estimator, f"{stage}/base")


for name, mk in R.BASELINES.items(): walk(name, mk())
VEC = {"sgd_char": "HashingVectorizer(analyzer=char_wb, ngram=(3,5) [(3,4) if n_train>30k], n_features=2^18 [2^17], first 1200 [800] chars, alternate_sign=False)",
       "hgb_style": "StylometricFeatures(), 25 dense features",
       "svm_logodds": "CountVectorizer(ngram=(1,2), min_df=3, max_features=60000) -> sublinear tf x |log-odds| (alpha=1, training folds only) -> L2",
       "cnb_word": "TfidfVectorizer(ngram=(1,2), min_df=3, max_features=60000, sublinear_tf=True)"}
CLF = {"sgd_char": SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=25, random_state=0),
       "svm_logodds": CalibratedClassifierCV(LinearSVC(), method="sigmoid", cv=3), "cnb_word": ComplementNB(),
       "hgb_style": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)}
for v in R.VIEWS:
    rows.append((f"CAFE view {v}", "vectoriser", VEC[v], {}))
    walk(f"CAFE view {v}", CLF[v], "classifier")
rows.append(("CAFE meta-learner", "classifier", "LogisticRegression", {"max_iter": 1000, "inputs": "4 out-of-fold probabilities (StratifiedKFold K=3, shuffle, seed 42)"}))
env = dict(python=sys.version.split()[0], sklearn=sklearn.__version__, numpy=numpy.__version__, scipy=scipy.__version__, pandas=pandas.__version__)
compact = {}
for n, st, c, nd in rows:
    compact.setdefault(n, []).append(c + ("(" + ", ".join(f"{k}={v}" for k, v in nd.items()) + ")" if nd else "()"))
md = ["| Model | Pipeline (vectoriser -> transform -> learner), non-default settings only |", "|---|---|"]
for n, parts in compact.items(): md.append(f"| {n} | " + " -> ".join(parts) + " |")
md.append("\nCommon protocol: documents truncated to the first 3000 characters; stratified 80/20 split (train_test_split, random_state=seed); "
          "word TF-IDF = ngram (1,2), min_df=3, max_features=40000 (random forest: 20000), sublinear_tf; voting ensemble = TF-IDF(40000) -> "
          "TruncatedSVD(100) -> Normalizer -> shift to positive -> hard vote; no class weighting; no tuning on the test set.\n")
md.append("Environment: " + ", ".join(f"{k} {v}" for k, v in env.items()))
open(f"{BASE}/results/hyperparams.md", "w").write("\n".join(md))
json.dump(dict(rows=[dict(model=n, stage=s, cls=c, params={k: str(v) for k, v in nd.items()}) for n, s, c, nd in rows], env=env),
          open(f"{BASE}/results/hyperparams.json", "w"), indent=2)
print("\n".join(md))
