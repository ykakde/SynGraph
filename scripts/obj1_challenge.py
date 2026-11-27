"""Tables II and III (syntactic challenge set), conditions A and B.
Usage: python scripts/obj1_challenge.py MODEL SEED A|B [--eval_only]
Objective 1 experiment: does the syntax graph carry attribute-binding
information that sequence / bag-of-words encoders miss?

Task: predict the 312 CUB part-attributes of an image from ONE of its
captions (masked BCE; labels with annotator certainty < 3 are ignored).
Models (same d=256, same tokens and POS tags):
  bow      - mean of word embeddings (no order, no structure)
  bilstm   - 2-layer BiLSTM (word order)
  gat_none - relational graph attention, self-loops only
  gat_chain- relational graph attention over adjacent-word edges (order, no syntax)
  gat_dep  - relational graph attention over dependency edges (ours)
Metrics on TEST-split captions: macro mAP (all / colour attributes /
binding-sensitive captions) and swap-test binding accuracy.
Usage: python obj1_experiment.py MODEL SEED
"""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import sys, json, time, pickle, random, collections
sys.path.insert(0, ROOT)
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import average_precision_score
from syngraph.encoder import (collate_graphs, SyntaxGraphEncoder, AttributeHead, BoWHead, BiLSTMHead)

MODEL, SEED, COND = sys.argv[1], int(sys.argv[2]), sys.argv[3]          # COND: A (CUB captions only) | B (+ copular augmentation)
EVAL_ONLY = "--eval_only" in sys.argv
EPOCHS = 8
BS, LR = 256, 1e-3
torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
torch.set_num_threads(2)
TAG = f"chal{COND}_{MODEL}_s{SEED}"
log_f = open(f"{ROOT}/logs/{TAG}.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log_f.write(s + "\n"); log_f.flush()

D = pickle.load(open(ROOT + "/data/cub_graphs.pkl", "rb"))
G, img = D["graphs"], D["img_idx"]
meta = np.load(ROOT + "/data/cub_meta.npz", allow_pickle=True)
Y, C, split, names = meta["Y"], meta["C"], meta["split"], list(meta["attr_names"])
T = torch.tensor(Y, dtype=torch.float32); M = torch.tensor(C >= 3, dtype=torch.float32)
CH = pickle.load(open(ROOT + "/data/challenge_set.pkl", "rb"))
if COND == "B":
    aug = CH["train_aug"]
    G = list(G) + [a["graph"] for a in aug]
    img = np.concatenate([img, np.array([a["img"] for a in aug])])
tr = [k for k in range(len(G)) if split[img[k]] == 1]
te = [k for k in range(len(G)) if split[img[k]] == 0]
cnt = collections.Counter(w for k in tr for w in G[k]["words"])
vocab = {"<pad>": 0, "<unk>": 1}
for w, c in cnt.items():
    if c >= 2: vocab[w] = len(vocab)
if EVAL_ONLY:   # condition A, seeds 1-2: reuse the models trained in the main experiment
    SAVED = torch.load(f"{ROOT}/results/phase1/obj1_{MODEL}_s{SEED}_model.pt", weights_only=False)
    vocab = SAVED["vocab"]
log(f"model={MODEL} seed={SEED} train_caps={len(tr)} test_caps={len(te)} vocab={len(vocab)}")

mode = dict(gat_none=dict(no_edges=True), gat_chain=dict(chain=True)).get(MODEL, {})
if MODEL == "bow": net = BoWHead(len(vocab), 312)
elif MODEL == "bilstm": net = BiLSTMHead(len(vocab), 312)
else: net = AttributeHead(SyntaxGraphEncoder(len(vocab)), 312)
n_params = sum(p.numel() for p in net.parameters())
log(f"params={n_params}")
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-2)
steps = EPOCHS * (len(tr) // BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)

def batch(idx, graphs=None):
    gs = graphs if graphs is not None else [G[k] for k in idx]
    return collate_graphs(gs, vocab, **mode)

def predict(graph_list, bs=1024):
    net.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(graph_list), bs):
            out.append(net(collate_graphs(graph_list[s:s + bs], vocab, **mode)))
    net.train(); return torch.cat(out)

def macro_map(P, idx, cols):
    ys, ms = Y[img[idx]], C[img[idx]] >= 3
    aps = []
    for j in cols:
        keep = ms[:, j]
        y = ys[keep, j]
        if y.sum() >= 5 and (1 - y).sum() >= 5:
            aps.append(average_precision_score(y, P[keep, j]))
    return 100 * float(np.mean(aps))

colour_cols = [j for j, n in enumerate(names) if "_color::" in n and "primary" not in n]
swap = pickle.load(open(ROOT + "/data/swap_set.pkl", "rb"))
def multi_head(g):
    heads = collections.defaultdict(set)
    for m, h in g["pairs"]: heads[g["words"][h]].add(g["words"][m])
    return len(heads) >= 2 and len(set(frozenset(v) for v in heads.values())) >= 2
sens = [k for k in te if multi_head(G[k])]

def evaluate():
    P = torch.sigmoid(predict([G[k] for k in te])).numpy()
    pos = {k: n for n, k in enumerate(te)}
    Ps = P[[pos[k] for k in sens]]
    lo = predict([G[it["cap_id"]] for it in swap]).numpy()
    ls = predict([it["swapped_graph"] for it in swap]).numpy()
    ok_o = np.array([lo[n, it["correct"]].sum() > lo[n, it["wrong"]].sum() for n, it in enumerate(swap)])
    # in the swapped caption the roles of correct/wrong attribute ids exchange
    ok_s = np.array([ls[n, it["wrong"]].sum() > ls[n, it["correct"]].sum() for n, it in enumerate(swap)])
    evaluate.items = dict(ok_o=ok_o.tolist(), ok_s=ok_s.tolist())
    ch = {}
    co = predict([x["graph"] for x in CH["test"]]).numpy(); cs = predict([x["swapped_graph"] for x in CH["test"]]).numpy()
    fam = np.array([x["family"] for x in CH["test"]])
    a_o = np.array([co[n, x["correct"]].sum() > co[n, x["wrong"]].sum() for n, x in enumerate(CH["test"])])
    a_s = np.array([cs[n, x["wrong"]].sum() > cs[n, x["correct"]].sum() for n, x in enumerate(CH["test"])])
    for f in CH["families"]:
        m = fam == f
        ch[f] = dict(mean=100 * (a_o[m].mean() + a_s[m].mean()) / 2, both=100 * (a_o[m] & a_s[m]).mean(), n=int(m.sum()))
    evaluate.items["challenge_both"] = (a_o & a_s).tolist(); evaluate.items["challenge_family"] = fam.tolist()
    evaluate.challenge = ch
    return dict(mAP_all=macro_map(P, te, range(312)), mAP_colour=macro_map(P, te, colour_cols),
                mAP_colour_sensitive=macro_map(Ps, sens, colour_cols),
                swap_acc_original=100 * ok_o.mean(), swap_acc_swapped=100 * ok_s.mean(),
                swap_acc_mean=100 * (ok_o.mean() + ok_s.mean()) / 2,
                swap_both_correct=100 * (ok_o & ok_s).mean())

t0 = time.time(); step = 0
if EVAL_ONLY:
    net.load_state_dict(SAVED["state"]); EPOCHS = 0; r = evaluate(); log("eval-only on saved model")
for ep in range(EPOCHS):
    perm = np.random.permutation(tr); tot = 0
    for s in range(0, len(perm) - BS + 1, BS):
        idx = perm[s:s + BS]
        logits = net(batch(idx))
        ii = torch.tensor(img[idx])
        loss = (F.binary_cross_entropy_with_logits(logits, T[ii], reduction="none") * M[ii]).sum() / M[ii].sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1; tot += loss.item()
    r = evaluate() if ep in (EPOCHS // 2 - 1, EPOCHS - 1) else {}
    if r: log("challenge", json.dumps({k: round(v["both"], 2) for k, v in evaluate.challenge.items()}))
    log(f"epoch {ep+1}/{EPOCHS} loss={tot/(len(perm)//BS):.4f} t={time.time()-t0:.0f}s "
        + " ".join(f"{k}={v:.2f}" for k, v in r.items()))
res = dict(model=MODEL, seed=SEED, cond=COND, eval_only=EVAL_ONLY, params=n_params, train_sec=time.time() - t0,
           **r, challenge=evaluate.challenge, per_item=evaluate.items)
json.dump(res, open(f"{ROOT}/results/phase1/{TAG}.json", "w"), indent=1)
log("FINAL", json.dumps({k: v for k, v in res.items() if k != "per_item"}))
