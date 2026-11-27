"""Aggregate Objective 1 results over seeds; split the swap test into
prenominal bindings (colour directly before its noun, possibly with other
adjectives in between: "dark grey wings") and long-range bindings
(copular / post-nominal / relative clauses: "the crown is red",
"wings that are black"). Paired significance tests vs gat_dep."""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import sys, json, glob, pickle, collections
sys.path.insert(0, ROOT)
import numpy as np
from scipy.stats import binomtest, ttest_rel
from syngraph.parse import POS_TAGS

swap = pickle.load(open(ROOT + "/data/swap_set.pkl", "rb"))
G = pickle.load(open(ROOT + "/data/cub_graphs.pkl", "rb"))["graphs"]
ADJ = POS_TAGS.index("ADJ")
PARTW = {"crown", "belly", "wing", "breast", "throat", "nape", "back", "forehead", "bill", "beak",
         "leg", "foot", "feet", "eye"}

def prenominal(g, c, p_words):
    w, pos = g["words"], g["pos"]
    ci = [k for k, x in enumerate(w) if x == c]
    pi = [k for k, x in enumerate(w) if x in p_words]
    for a in ci:
        for b in pi:
            if b > a and all(pos[k] == ADJ or w[k] in ("and", "dark", "light", "bright", "pale")
                             for k in range(a + 1, b)):
                return True
    return False

PW = {"bill": {"bill", "beak"}, "leg": {"leg", "foot", "feet"}}
kind = []
for it in swap:
    g = G[it["cap_id"]]
    a = prenominal(g, it["c1"], PW.get(it["p1"], {it["p1"]}))
    b = prenominal(g, it["c2"], PW.get(it["p2"], {it["p2"]}))
    kind.append("prenominal" if a and b else "long-range")
kind = np.array(kind)
print("swap items:", collections.Counter(kind))

models = ["bow", "bilstm", "gat_none", "gat_chain", "gat_dep"]
R = collections.defaultdict(list)
for f in glob.glob(ROOT + "/results/phase1/obj1_*_s[0-9].json"):
    r = json.load(open(f)); R[r["model"]].append(r)
keys = ["mAP_all", "mAP_colour", "mAP_colour_sensitive", "swap_acc_mean", "swap_both_correct"]
table = {}
for m in models:
    rs = sorted(R[m], key=lambda r: r["seed"])
    row = {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))) for k in keys}
    row["seeds"] = [r["seed"] for r in rs]; row["params"] = rs[0]["params"]
    items = [r for r in rs if "per_item" in r]
    for sub in ("prenominal", "long-range"):
        mask = kind == sub
        vals = [100 * np.mean((np.array(r["per_item"]["ok_o"]) & np.array(r["per_item"]["ok_s"]))[mask]) for r in items]
        row[f"both_{sub}"] = (float(np.mean(vals)), float(np.std(vals))) if vals else None
    table[m] = row
tests = {}
for m in models[:-1]:
    a = {r["seed"]: r for r in R[m]}; b = {r["seed"]: r for r in R["gat_dep"]}
    common = sorted(set(a) & set(b))
    t = {}
    if len(common) >= 2:
        for k in ("mAP_all", "swap_both_correct"):
            t[k + "_paired_t_p"] = float(ttest_rel([b[s][k] for s in common], [a[s][k] for s in common]).pvalue)
    # pooled McNemar over seeds with per-item results (swap both-correct)
    n01 = n10 = 0
    per_sub = collections.Counter()
    for s in common:
        if "per_item" in a[s] and "per_item" in b[s]:
            xa = np.array(a[s]["per_item"]["ok_o"]) & np.array(a[s]["per_item"]["ok_s"])
            xb = np.array(b[s]["per_item"]["ok_o"]) & np.array(b[s]["per_item"]["ok_s"])
            n01 += int((~xa & xb).sum()); n10 += int((xa & ~xb).sum())
            for sub in ("prenominal", "long-range"):
                mk = kind == sub
                per_sub[sub + "_dep_only"] += int((~xa & xb)[mk].sum()); per_sub[sub + "_base_only"] += int((xa & ~xb)[mk].sum())
    if n01 + n10:
        t["swap_both_mcnemar"] = dict(dep_only=n01, other_only=n10,
                                      p=float(binomtest(n01, n01 + n10, 0.5, alternative="greater").pvalue))
        for sub in ("prenominal", "long-range"):
            d, o = per_sub[sub + "_dep_only"], per_sub[sub + "_base_only"]
            t[f"mcnemar_{sub}"] = dict(dep_only=d, other_only=o,
                                       p=float(binomtest(d, d + o, 0.5, alternative="greater").pvalue) if d + o else 1.0)
    tests[f"gat_dep_vs_{m}"] = t
out = dict(n_swap=dict(collections.Counter(kind)), table=table, tests=tests)
json.dump(out, open(ROOT + "/results/phase1/obj1_summary.json", "w"), indent=1)
print(f"{'model':10s} {'mAP':>12s} {'mAPcol':>12s} {'swap_mean':>12s} {'both':>12s} {'both_pre':>12s} {'both_long':>12s}")
for m in models:
    r = table[m]; f = lambda v: f"{v[0]:.2f}±{v[1]:.2f}" if v else "-"
    print(f"{m:10s} {f(r['mAP_all']):>12s} {f(r['mAP_colour']):>12s} {f(r['swap_acc_mean']):>12s} "
          f"{f(r['swap_both_correct']):>12s} {f(r['both_prenominal']):>12s} {f(r['both_long-range']):>12s}  seeds={r['seeds']}")
print(json.dumps(tests, indent=1))
