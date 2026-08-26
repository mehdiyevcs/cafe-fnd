"""Build data/<corpus>.pkl (columns text, label; 1 = fake, 0 = real) from the raw public sources.

Usage: python src/prep_data.py --isot DIR --kaggle CSV --mcintire CSV --liar DIR

  --isot      directory with True.csv and Fake.csv (Ahmed et al., 2017)
  --kaggle    train.csv of the Kaggle fake-news competition
  --mcintire  fake_and_real_news_dataset.csv (McIntire)
  --liar      dataset/tsv directory of LIAR-PLUS (train2.tsv, val2.tsv, test2.tsv)

WELFake is reconstructed from its constituents (Kaggle, McIntire, ISOT). Text is stripped,
empty rows are dropped and exact duplicates removed, so the row order is deterministic.
MegaFake is built separately by src/prep_megafake.py.
"""
import argparse, csv, os, sys
import pandas as pd
csv.field_size_limit(sys.maxsize)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{BASE}/data"

ap = argparse.ArgumentParser()
ap.add_argument("--isot", required=True); ap.add_argument("--kaggle", required=True)
ap.add_argument("--mcintire", required=True); ap.add_argument("--liar", required=True)
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)


def save(df, name):
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)[["text", "label"]]
    df.to_pickle(f"{OUT}/{name}.pkl")
    print(f"{name}: n={len(df)} fake={int((df.label == 1).sum())} real={int((df.label == 0).sum())}")
    return df


def title_plus_text(d):
    return d["title"].fillna("") + ". " + d["text"].fillna("")


t = pd.read_csv(f"{a.isot}/True.csv"); t["text"] = title_plus_text(t); t["label"] = 0
f = pd.read_csv(f"{a.isot}/Fake.csv"); f["text"] = title_plus_text(f); f["label"] = 1
isot = save(pd.concat([t[["text", "label"]], f[["text", "label"]]], ignore_index=True), "isot")

k = pd.read_csv(a.kaggle); k["text"] = title_plus_text(k)
kaggle = save(k[["text", "label"]], "kaggle")

m = pd.read_csv(a.mcintire); m["text"] = title_plus_text(m)
m["label"] = (m["label"].astype(str).str.upper() == "FAKE").astype(int)
mcintire = save(m[["text", "label"]], "mcintire")

save(pd.concat([kaggle, mcintire, isot], ignore_index=True), "welfake_recon")

COLS = ["col0", "id", "label6", "statement", "subject", "speaker", "job", "state", "party",
        "c_bt", "c_f", "c_ht", "c_mt", "c_pf", "context", "justification"]


def load_liar(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) < 4:
                continue
            rows.append(row[:16] + [""] * (16 - len(row[:16])))
    return pd.DataFrame(rows, columns=COLS)


liar = pd.concat([load_liar(f"{a.liar}/{x}") for x in ["train2.tsv", "val2.tsv", "test2.tsv"]], ignore_index=True)
liar = liar[liar["label6"].isin({"pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"})]
liar["label"] = liar["label6"].isin({"pants-fire", "false", "barely-true"}).astype(int)
liar["text"] = liar["statement"].fillna("")
save(liar[["text", "label"]], "liar")
