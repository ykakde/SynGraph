"""Robustness check: evaluate condition-A encoders (saved models, seeds 1-2) on ALL
challenge rewrites, including those the parser analyses incorrectly.
Removes the selection bias of keeping only correctly parsed sentences."""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import sys, json, pickle
sys.path.insert(0, ROOT)
import numpy as np, torch
from scipy.stats import binomtest
from syngraph.encoder import collate_graphs, SyntaxGraphEncoder, AttributeHead, BiLSTMHead

ALL = pickle.load(open(ROOT + "/data/challenge_unfiltered.pkl", "rb"))
LONG = ["copular", "relative", "whose", "contrast", "distractor"]
fam = np.array([x["family"] for x in ALL]); ok_parse = np.array([x["parse_ok"] for x in ALL])
res, both = {}, {}
for m in ["bilstm", "gat_chain", "gat_dep"]:
    for s in (1, 2):
        S = torch.load(f"{ROOT}/results/phase1/obj1_{m}_s{s}_model.pt", weights_only=False)
        V = S["vocab"]
        net = BiLSTMHead(len(V), 312) if m == "bilstm" else AttributeHead(SyntaxGraphEncoder(len(V)), 312)
        net.load_state_dict(S["state"]); net.eval()
        mode = dict(chain=True) if m == "gat_chain" else {}
        def pred(gs):
            with torch.no_grad():
                return torch.cat([net(collate_graphs(gs[i:i + 1024], V, **mode)) for i in range(0, len(gs), 1024)]).numpy()
        po, ps = pred([x["graph"] for x in ALL]), pred([x["swapped_graph"] for x in ALL])
        a = np.array([po[n, x["correct"]].sum() > po[n, x["wrong"]].sum() for n, x in enumerate(ALL)])
        b = np.array([ps[n, x["wrong"]].sum() > ps[n, x["correct"]].sum() for n, x in enumerate(ALL)])
        both[(m, s)] = a & b
r = {}
for m in ["bilstm", "gat_chain", "gat_dep"]:
    row = {}
    for name, mask in [("long_range_all_items", np.isin(fam, LONG)),
                       ("long_range_parse_ok", np.isin(fam, LONG) & ok_parse),
                       ("long_range_parse_failed", np.isin(fam, LONG) & ~ok_parse),
                       ("prenominal_all_items", fam == "prenominal")]:
        row[name] = dict(both=float(np.mean([100 * both[(m, s)][mask].mean() for s in (1, 2)])), n=int(mask.sum()))
    r[m] = row
t = {}
for m in ["bilstm", "gat_chain"]:
    for name, mask in [("long_range_all_items", np.isin(fam, LONG)), ("long_range_parse_failed", np.isin(fam, LONG) & ~ok_parse)]:
        d = sum(int((both[("gat_dep", s)] & ~both[(m, s)])[mask].sum()) for s in (1, 2))
        o = sum(int((~both[("gat_dep", s)] & both[(m, s)])[mask].sum()) for s in (1, 2))
        t[f"gat_dep_vs_{m}_{name}"] = dict(dep_only=d, other_only=o,
                                            p=float(binomtest(d, d + o, 0.5, alternative="greater").pvalue) if d + o else 1.0)
json.dump(dict(results=r, mcnemar=t), open(ROOT + "/results/phase1/challenge_unfiltered.json", "w"), indent=1)
for m, row in r.items():
    print(m.ljust(10), {k: f"{v['both']:.1f}% (n={v['n']})" for k, v in row.items()})
for k, v in t.items(): print(k, v)
