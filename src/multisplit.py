"""Statistics over the repeated splits. Aggregates results/<corpus>.json and results/<corpus>_s<seed>.json:
mean, standard deviation and 95% t-interval of accuracy per model, the paired difference between CAFE-FND
and the strongest baseline with its interval, Cohen's d and a paired t-test. The strongest baseline is
taken both per split (by test accuracy) and once for all splits (highest mean accuracy).
Writes results/multisplit/{summary.json, table.md}."""
import os, json, glob, numpy as np, pandas as pd
from scipy import stats
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{BASE}/results/multisplit"; os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 1, 2, 3, 4]


def load(ds, seed):
    f = f"{BASE}/results/{ds}.json" if seed == 42 else f"{BASE}/results/{ds}_s{seed}.json"
    return json.load(open(f)) if os.path.exists(f) else None


def ci(x, lo_clip=None, hi_clip=None):
    """Mean, SD and 95% t-interval; accuracy intervals are clipped to [0, 100]."""
    x = np.asarray(x, float); n = len(x)
    if n < 2: return (float(x.mean()), float("nan"), float("nan"), float("nan"))
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    lo, hi = x.mean() - h, x.mean() + h
    if lo_clip is not None: lo = max(lo, lo_clip)
    if hi_clip is not None: hi = min(hi, hi_clip)
    return (float(x.mean()), float(x.std(ddof=1)), float(lo), float(hi))


corpora = sorted({os.path.basename(f).replace(".json", "").split("_s")[0] for f in glob.glob(f"{BASE}/results/*.json")
                  if "_s" in f or os.path.exists(f"{BASE}/results/{os.path.basename(f)[:-5]}_s1.json")})
summary = {}; lines = []
for ds in corpora:
    runs = {s: r for s in SEEDS if (r := load(ds, s))}
    if len(runs) < 2: continue
    models = sorted({m for r in runs.values() for m in r["models"] if not m.startswith("CAFE-FND (")})
    acc = {m: [100 * runs[s]["models"][m]["accuracy"] for s in runs if m in runs[s]["models"]] for m in models}
    tab = {m: ci(v, 0.0, 100.0) for m, v in acc.items()}
    base = [m for m in models if not m.startswith("CAFE")]
    d_test = [100 * runs[s]["models"]["CAFE-FND"]["accuracy"] - max(100 * runs[s]["models"][b]["accuracy"] for b in base) for s in runs]
    fixed = max(base, key=lambda b: tab[b][0])
    d_fixed = [100 * (runs[s]["models"]["CAFE-FND"]["accuracy"] - runs[s]["models"][fixed]["accuracy"]) for s in runs]
    dd = np.array(d_fixed); cohen = float(dd.mean() / dd.std(ddof=1)) if len(dd) > 1 and dd.std(ddof=1) > 0 else float("nan")
    tt = stats.ttest_1samp(dd, 0.0) if len(dd) > 1 else None
    summary[ds] = dict(n_splits=len(runs), seeds=list(runs), per_model=tab, delta_vs_per_split_best=ci(d_test),
                       fixed_best_baseline=fixed, delta_vs_fixed_best=ci(d_fixed), cohens_d=cohen,
                       paired_t_p=float(tt.pvalue) if tt else None)
    lines.append(f"### {ds} ({len(runs)} splits: {list(runs)})\n\n| model | mean | SD | 95% CI |\n|---|---|---|---|\n"
                 + "\n".join(f"| {m} | {v[0]:.2f} | {v[1]:.2f} | [{v[2]:.2f}, {v[3]:.2f}] |" for m, v in sorted(tab.items(), key=lambda kv: -kv[1][0]))
                 + f"\n\ndelta vs best per split: {ci(d_test)[0]:+.2f} (SD {ci(d_test)[1]:.2f}); delta vs fixed best ({fixed}): "
                 + f"{ci(d_fixed)[0]:+.2f} [{ci(d_fixed)[2]:+.2f}, {ci(d_fixed)[3]:+.2f}], d={cohen:.2f}, paired t p={tt.pvalue if tt else float('nan'):.3g}\n")
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
open(f"{OUT}/table.md", "w").write("\n".join(lines)); print("\n".join(lines))
