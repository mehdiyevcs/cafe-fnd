"""Accuracy reachable from source cues alone: a logistic regression on binary indicators of the
patterns in artifact_audit.PATTERNS and the rules in clean_artifacts.RULES, with no word features.
Writes results/artifact_audit/artifact_only_acc.json."""
import os, re, sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{BASE}/src")
from artifact_audit import PATTERNS
from clean_artifacts import RULES
PATS = [(n, re.compile(p, re.I | re.M)) for n, p in PATTERNS.items()] + \
       [(n, re.compile(p, re.I | re.M)) for n, p, _ in RULES if n != "whitespace"]


def feats(texts):
    return np.array([[bool(rx.search(t)) for _, rx in PATS] for t in texts], dtype=float)


out = {}
for ds in ["welfake_recon", "isot", "kaggle", "megafake", "liar"]:
    df = pd.read_pickle(f"{BASE}/data/{ds}.pkl"); sp = np.load(f"{BASE}/results/{ds}/split.npz")
    X = [t[:3000] for t in df.text]; y = df.label.values
    F = feats(X); clf = LogisticRegression(max_iter=2000).fit(F[sp["tri"]], y[sp["tri"]])
    acc = (clf.predict(F[sp["tei"]]) == y[sp["tei"]]).mean(); out[ds] = float(acc)
    print(f"{ds}: artifact-only accuracy = {100 * acc:.2f}%  (majority class = {100 * max(y.mean(), 1 - y.mean()):.2f}%)")
json.dump(out, open(f"{BASE}/results/artifact_audit/artifact_only_acc.json", "w"), indent=2)
