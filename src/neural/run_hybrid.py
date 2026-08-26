"""Attention-BiLSTM baseline over a trainable embedding, trained on the CAFE-FND splits (GPU).

Usage: python run_hybrid.py --data DATA_DIR --out OUT_DIR --datasets ... [--seed 42] [--epochs 5]
Same input layout and output files as run_transformers.py; the tag is bilstm_att.
"""
import argparse, os, json, time, re, numpy as np, pandas as pd, torch, torch.nn as nn
from collections import Counter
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


ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--datasets", nargs="+", default=["liar", "megafake", "kaggle", "isot", "welfake_recon"])
ap.add_argument("--seed", type=int, default=42); ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--max_len", type=int, default=400); ap.add_argument("--vocab", type=int, default=60000)
ap.add_argument("--emb", type=int, default=200); ap.add_argument("--hid", type=int, default=128); ap.add_argument("--bs", type=int, default=64)
a = ap.parse_args(); tag = "bilstm_att" if a.seed == 42 else f"bilstm_att_s{a.seed}"
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
TOK = re.compile(r"[a-z0-9']+|[^\sa-z0-9]")


def toks(t): return TOK.findall(t.lower())[:a.max_len]


class Net(nn.Module):
    def __init__(s, V):
        super().__init__()
        s.emb = nn.Embedding(V, a.emb, padding_idx=0); s.lstm = nn.LSTM(a.emb, a.hid, batch_first=True, bidirectional=True)
        s.att = nn.Linear(2 * a.hid, 1); s.drop = nn.Dropout(0.3); s.out = nn.Linear(2 * a.hid, 2)

    def forward(s, x):
        m = (x != 0); h, _ = s.lstm(s.drop(s.emb(x))); e = s.att(h).squeeze(-1).masked_fill(~m, -1e4)
        w = torch.softmax(e, 1).unsqueeze(-1); return s.out(s.drop((w * h).sum(1)))


for ds in a.datasets:
    od = f"{a.out}/{ds}"; os.makedirs(od, exist_ok=True)
    if os.path.exists(f"{od}/base_{tag}.json"): print("skip", ds); continue
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    texts, y = load_corpus(a.data, ds); sp = np.load(f"{a.data}/{ds}/split.npz")
    X = [toks(t[:3000]) for t in texts]
    tr, te = sp["tri"], sp["tei"]; cnt = Counter(w for i in tr for w in X[i])
    vocab = {w: i + 2 for i, (w, _) in enumerate(cnt.most_common(a.vocab - 2))}

    def enc(idx):
        M = np.zeros((len(idx), a.max_len), dtype=np.int64)
        for r, i in enumerate(idx):
            ids = [vocab.get(w, 1) for w in X[i]]; M[r, :len(ids)] = ids
        return torch.tensor(M)

    Xtr, Xte = enc(tr), enc(te); ytr = torch.tensor(y[tr]); yte = y[te]
    net = Net(len(vocab) + 2).to(dev); opt = torch.optim.Adam(net.parameters(), lr=1e-3); lossf = nn.CrossEntropyLoss()
    t0 = time.time(); net.train()
    for ep in range(a.epochs):
        perm = torch.randperm(len(tr)); tot = 0
        for i in range(0, len(tr), a.bs):
            b = perm[i:i + a.bs]; xb, yb = Xtr[b].to(dev), ytr[b].to(dev)
            opt.zero_grad(); l = lossf(net(xb), yb); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tot += l.item()
        print(f"[{ds}][{tag}] ep{ep + 1} loss {tot / (len(tr) / a.bs):.4f}", flush=True)
    train_secs = time.time() - t0; net.eval(); probs = []; t1 = time.time()
    with torch.no_grad():
        for i in range(0, len(te), 256): probs.append(torch.softmax(net(Xte[i:i + 256].to(dev)), -1)[:, 1].cpu().numpy())
    p = np.concatenate(probs); pred = (p > 0.5).astype(int); infer = time.time() - t1
    m = dict(accuracy=accuracy_score(yte, pred), precision=precision_score(yte, pred, zero_division=0),
             recall=recall_score(yte, pred, zero_division=0), f1=f1_score(yte, pred, zero_division=0),
             macro_f1=f1_score(yte, pred, average="macro"), secs=round(train_secs, 1), train_secs=round(train_secs, 1),
             infer_secs=round(infer, 1), docs_per_sec=round(len(yte) / infer, 1), hardware=dev,
             model="BiLSTM with attention, trainable embedding", params_M=round(sum(q.numel() for q in net.parameters()) / 1e6, 1), seed=a.seed)
    np.save(f"{od}/pred_{tag}.npy", pred); np.save(f"{od}/prob_{tag}.npy", p); json.dump(m, open(f"{od}/base_{tag}.json", "w"), indent=2)
    print(f"[{ds}][{tag}] acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} {train_secs / 60:.1f}min", flush=True)
print("ALL_DONE")
