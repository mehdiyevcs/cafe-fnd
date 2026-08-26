"""Fine-tune a transformer classifier on the CAFE-FND splits (GPU).

Usage: python run_transformers.py --data DATA_DIR --out OUT_DIR --model roberta-base \
           --datasets welfake_recon megafake isot kaggle liar [--seed 42] [--epochs 3] [--max_len 512]

DATA_DIR holds <corpus>.pkl or <corpus>.csv.gz (columns text, label) and <corpus>/split.npz (tri, tei).
For each corpus the script writes into OUT_DIR/<corpus>/:
    pred_<tag>.npy    test predictions (1 = fake)
    prob_<tag>.npy    fake-class probabilities
    base_<tag>.json   accuracy, precision, recall, F1, macro-F1, training and inference time, throughput
where <tag> is the short model name, with _s<seed> appended for seeds other than 42.
Protocol: documents truncated to the first 3000 characters before tokenisation, max_len 512,
lr 2e-5, 3 epochs, batch 16, 6% linear warm-up, weight decay 0.01, fp16, gradient clipping 1.0.
The last epoch is used; there is no early stopping and no model selection on the test set.
"""
import argparse, os, json, time, numpy as np, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def load_corpus(data_dir, ds):
    csv = os.path.join(data_dir, ds + ".csv.gz"); pkl = os.path.join(data_dir, ds + ".pkl")
    if os.path.exists(csv):
        df = pd.read_csv(csv, keep_default_na=False, dtype={"label": int})
    elif os.path.exists(pkl):
        df = pd.read_pickle(pkl)
    else:
        raise SystemExit(f"{ds}: found neither {csv} nor {pkl}")
    return df["text"].astype(str).tolist(), df["label"].to_numpy()


ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="distilbert-base-uncased"); ap.add_argument("--tag", default=None)
ap.add_argument("--datasets", nargs="+", default=["liar", "megafake", "kaggle", "isot", "welfake_recon"])
ap.add_argument("--seed", type=int, default=42); ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--max_len", type=int, default=512); ap.add_argument("--truncate_chars", type=int, default=3000)
a = ap.parse_args()
SHORT = {"distilbert-base-uncased": "distilbert", "bert-base-uncased": "bert", "roberta-base": "roberta",
         "microsoft/deberta-v3-base": "deberta", "google/electra-base-discriminator": "electra"}
tag = a.tag or SHORT.get(a.model, a.model.split("/")[-1]); tag = tag if a.seed == 42 else f"{tag}_s{a.seed}"
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
hw = torch.cuda.get_device_name(0) if dev == "cuda" else dev


class DS(Dataset):
    def __init__(s, enc, y): s.enc, s.y = enc, y
    def __len__(s): return len(s.y)
    def __getitem__(s, i): return {k: torch.tensor(v[i]) for k, v in s.enc.items()} | {"labels": torch.tensor(int(s.y[i]))}


for ds in a.datasets:
    od = f"{a.out}/{ds}"; os.makedirs(od, exist_ok=True)
    if os.path.exists(f"{od}/base_{tag}.json"): print("skip", ds, tag); continue
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    texts, y = load_corpus(a.data, ds); sp = np.load(f"{a.data}/{ds}/split.npz")
    X = [t[:a.truncate_chars] for t in texts]
    Xtr, ytr = [X[i] for i in sp["tri"]], y[sp["tri"]]; Xte, yte = [X[i] for i in sp["tei"]], y[sp["tei"]]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).to(dev)
    t0 = time.time()
    enc_tr = tok(Xtr, truncation=True, max_length=a.max_len, padding="max_length")
    enc_te = tok(Xte, truncation=True, max_length=a.max_len, padding="max_length")
    dl = DataLoader(DS(enc_tr, ytr), batch_size=a.bs, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = len(dl) * a.epochs; sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    model.train()
    for ep in range(a.epochs):
        tot = 0.0
        for i, b in enumerate(dl):
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                loss = model(**b).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); tot += loss.item()
            if i % 200 == 0: print(f"[{ds}][{tag}] ep{ep + 1} step {i}/{len(dl)} loss {tot / (i + 1):.4f}", flush=True)
    train_secs = time.time() - t0
    model.eval(); probs = []; t1 = time.time()
    with torch.no_grad():
        for b in DataLoader(DS(enc_te, yte), batch_size=64):
            b = {k: v.to(dev) for k, v in b.items() if k != "labels"}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                probs.append(torch.softmax(model(**b).logits.float(), -1)[:, 1].cpu().numpy())
    infer_secs = time.time() - t1; p = np.concatenate(probs); pred = (p > 0.5).astype(int)
    m = dict(accuracy=accuracy_score(yte, pred), precision=precision_score(yte, pred, zero_division=0),
             recall=recall_score(yte, pred, zero_division=0), f1=f1_score(yte, pred, zero_division=0),
             macro_f1=f1_score(yte, pred, average="macro"), secs=round(train_secs, 1), train_secs=round(train_secs, 1),
             infer_secs=round(infer_secs, 1), docs_per_sec=round(len(yte) / infer_secs, 1), hardware=hw, model=a.model,
             params_M=round(sum(q.numel() for q in model.parameters()) / 1e6, 1),
             epochs=a.epochs, lr=a.lr, batch=a.bs, max_len=a.max_len, seed=a.seed)
    np.save(f"{od}/pred_{tag}.npy", pred); np.save(f"{od}/prob_{tag}.npy", p); json.dump(m, open(f"{od}/base_{tag}.json", "w"), indent=2)
    print(f"[{ds}][{tag}] acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} train={train_secs / 60:.1f}min infer={infer_secs:.0f}s ({hw})", flush=True)
    del model
    if dev == "cuda": torch.cuda.empty_cache()
print("ALL_DONE")
