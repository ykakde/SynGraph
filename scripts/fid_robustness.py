"""Table V: FID on random prompt subsets (N = 250/500/750/1000) and mean rank
over 200 paired bootstrap resamples.
Usage: python scripts/fid_robustness.py RUN_DIR   (folder with feat_*.npz)
"""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import sys, os, json, pickle, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/run"
sys.argv = ["x"]; sys.path.insert(0, ROOT + "/scripts")
import eval_generated as E
meta = np.load(ROOT + "/data/cub_meta.npz", allow_pickle=True)
P = pickle.load(open(ROOT + "/data/prompt_sets.pkl", "rb"))
real = np.load(f"{R}/feat_real.npz")["pool"].astype(np.float64)[meta["split"] == 0]
M = ["base", "lora", "syngraph", "abl_no_bind", "syngraph_v2"]
G = {}
for m in M:
    g = np.load(f"{R}/feat_gen_{m}.npz"); idx = {k: n for n, k in enumerate(g["ids"])}
    G[m] = g["pool"].astype(np.float64)[[idx[p["prompt_id"]] for p in P["fid"]]]
rng = np.random.RandomState(0); out = {"subset": {}, "bootstrap": {}}
for N in [250, 500, 750, 1000]:
    reps = 1 if N == 1000 else 20
    subs = [np.arange(1000) if N == 1000 else rng.choice(1000, N, replace=False) for _ in range(reps)]
    fids = {m: [E.fid_fast(real, G[m][s]) for s in subs] for m in M}     # same subsets for every model
    out["subset"][N] = {m: [float(np.mean(fids[m])), float(np.std(fids[m]))] for m in M}
    best = [min(M, key=lambda m: fids[m][i]) for i in range(len(subs))]
    out["subset"][N]["pct_best"] = 100.0 * float(np.mean([b == "syngraph_v2" for b in best]))   # Table V, last row
    out["subset"][N]["best_in_all_subsets"] = all(b == "syngraph_v2" for b in best)
    print(N, {m: round(out["subset"][N][m][0], 2) for m in M}, "SynGraph-II best in", out["subset"][N]["pct_best"], "%", flush=True)
B = 200; ranks = {m: [] for m in M}
for b in range(B):
    ix = rng.choice(1000, 1000)
    f = {m: E.fid_fast(real, G[m][ix]) for m in M}
    order = sorted(M, key=f.get)
    for m in M: ranks[m].append(order.index(m) + 1)
out["bootstrap"] = {m: dict(mean_rank=float(np.mean(ranks[m])), pct_rank1=float(np.mean(np.array(ranks[m]) == 1) * 100)) for m in M}
print(out["bootstrap"])
json.dump(out, open(ROOT + "/results/diffusion/fid_robustness.json", "w"), indent=1)
