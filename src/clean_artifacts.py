"""Artifact-controlled corpora: normalise source and formatting cues that identify the outlet or
the scraping pipeline rather than the content. Row order is kept, so results/<corpus>/split.npz
applies unchanged. Writes data/<corpus>_clean.pkl, results/artifact_audit/rules.json and
results/artifact_audit/clean_stats.json."""
import os, re, json, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTLETS = r"reuters|breitbart(?: news)?|infowars|21st ?century ?wire|the new york times|nytimes|washington post|fox news|cnn|associated press|\bap\b|bbc(?: news)?|huffington post|huffpost|daily caller|the guardian|politico|buzzfeed|the onion|thehill|the hill"
RULES = [
    ("reuters_dateline", r"(?:(?<=\. )|(?<=\n)|^)[A-Z][A-Za-z .,'/-]{0,50}?\s?\(reuters\)\s*[-–—]?\s*", " "),
    ("reuters_paren", r"\(reuters\)", " "),
    ("caps_dateline", r"(?:(?<=\. )|(?<=\n)|^)[A-Z][A-Z .,'/]{2,40},?(?:\s[A-Z][a-z]+ \d{1,2})?\s*[-–—]\s+(?=[A-Z])", " "),
    ("url", r"(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|org|net|co\.uk|gov)(?:/\S*)?", " "),
    ("twitter_pic", r"pic\.twitter\.com/\S+", " "),
    ("handle", r"(?<![\w@])@\w{2,}", " "),
    ("email", r"[\w.+-]+@[\w-]+\.[\w.]+", " "),
    ("image_credit", r"\b(?:featured image|getty images?|getty|screengrab|screenshot|screen ?capture|image(?:s)?(?: credit)?(?: via| by|:)|photo(?:s)? (?:via|by|credit|:)|flickr|wikimedia commons)\b[^\n.]{0,60}", " "),
    ("video_tag", r"\[(?:video|image|photo|watch)\]|\((?:video|image|photo)\)|\bwatch:\s", " "),
    ("boilerplate", r"\b(?:read more(?: here| at)?|click here|share this(?: article)?|subscribe to our[^\n.]{0,40}|follow us on[^\n.]{0,40}|continue reading|advertisement)\b", " "),
    ("outlet_names", r"\b(?:" + OUTLETS + r")\b", " "),
    ("whitespace", r"[ \t]{2,}", " "),
]
COMPILED = [(n, re.compile(p, re.I | re.M), r) for n, p, r in RULES]


def clean(t):
    hits = {}
    for n, rx, r in COMPILED:
        t, k = rx.subn(r, t); hits[n] = k
    return t.strip(), hits


if __name__ == "__main__":
    stats = {}
    for ds in ["welfake_recon", "isot", "kaggle"]:
        df = pd.read_pickle(f"{BASE}/data/{ds}.pkl"); out = []; agg = {}; changed = 0; removed = 0
        for t in df.text:
            c, h = clean(t); out.append(c); changed += c != t; removed += len(t) - len(c)
            for k, v in h.items(): agg[k] = agg.get(k, 0) + (v > 0)
        df2 = df.copy(); df2["text"] = out
        empty = int((df2.text.str.len() == 0).sum()); df2.loc[df2.text.str.len() == 0, "text"] = "."
        df2.to_pickle(f"{BASE}/data/{ds}_clean.pkl")
        stats[ds] = dict(n=len(df), docs_changed_pct=100 * changed / len(df), mean_chars_removed=removed / len(df),
                         empty_after=empty, docs_hit_pct={k: 100 * v / len(df) for k, v in agg.items()})
        print(ds, f"changed={100 * changed / len(df):.1f}% mean_removed={removed / len(df):.0f} chars empty={empty}")
    os.makedirs(f"{BASE}/results/artifact_audit", exist_ok=True)
    json.dump(stats, open(f"{BASE}/results/artifact_audit/clean_stats.json", "w"), indent=2)
    json.dump([dict(name=n, pattern=p, replacement=r) for n, p, r in RULES],
              open(f"{BASE}/results/artifact_audit/rules.json", "w"), indent=2)
