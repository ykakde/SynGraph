"""Tables II and III: aggregate the syntactic challenge results (conditions A and B).
A: encoders trained on CUB captions only.
B: + copular rewrites of TRAIN captions; relative / whose / contrast / distractor stay unseen.
Reports swap 'both-correct' % per family (mean ± std over seeds), the long-range
average, paired t-tests over seeds and exact McNemar tests pooled over seeds."""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import json, glob, collections
import numpy as np
from scipy.stats import binomtest, ttest_rel

FAMS = ["prenominal", "copular", "relative", "whose", "contrast", "distractor"]
LONG = ["copular", "relative", "whose", "contrast", "distractor"]
UNSEEN_B = ["relative", "whose", "contrast", "distractor"]
MODELS = ["bow", "gat_none", "bilstm", "gat_chain", "gat_dep"]
out = {}
for cond in ("A", "B"):
    R = collections.defaultdict(dict)
    for f in glob.glob(f"{ROOT}/results/phase1/chal{cond}_*_s[0-9].json"):
        r = json.load(open(f)); R[r["model"]][r["seed"]] = r
    tab, tests = {}, {}
    for m in MODELS:
        if not R[m]: continue
        seeds = sorted(R[m])
        row = {"seeds": seeds}
        for f in FAMS:
            v = [R[m][s]["challenge"][f]["both"] for s in seeds]
            row[f] = (float(np.mean(v)), float(np.std(v)))
        for name, fams in (("long_range_avg", LONG), ("unseen_avg", UNSEEN_B)):
            v = [np.mean([R[m][s]["challenge"][f]["both"] for f in fams]) for s in seeds]
            row[name] = (float(np.mean(v)), float(np.std(v)))
        v = [R[m][s]["mAP_all"] for s in seeds]; row["mAP_cub"] = (float(np.mean(v)), float(np.std(v)))
        v = [R[m][s]["swap_both_correct"] for s in seeds]; row["swap_both_cub"] = (float(np.mean(v)), float(np.std(v)))
        row["n"] = {f: R[m][seeds[0]]["challenge"][f]["n"] for f in FAMS}
        tab[m] = row
    for m in MODELS[:-1]:
        if not R[m] or not R["gat_dep"]: continue
        common = sorted(set(R[m]) & set(R["gat_dep"]))
        t = {"seeds": common}
        if len(common) >= 2:
            for name, fams in (("long_range_avg", LONG), ("unseen_avg", UNSEEN_B)):
                a = [np.mean([R["gat_dep"][s]["challenge"][f]["both"] for f in fams]) for s in common]
                b = [np.mean([R[m][s]["challenge"][f]["both"] for f in fams]) for s in common]
                t[name + "_paired_t_p"] = float(ttest_rel(a, b).pvalue) if len(common) > 1 else None
        for f in FAMS + ["long_range_all"]:
            n01 = n10 = 0
            for s in common:
                fd = np.array(R["gat_dep"][s]["per_item"]["challenge_family"])
                xd = np.array(R["gat_dep"][s]["per_item"]["challenge_both"])
                xm = np.array(R[m][s]["per_item"]["challenge_both"])
                mk = np.isin(fd, LONG) if f == "long_range_all" else fd == f
                n01 += int((xd & ~xm)[mk].sum()); n10 += int((~xd & xm)[mk].sum())
            t[f] = dict(dep_only=n01, other_only=n10,
                        p=float(binomtest(n01, n01 + n10, 0.5, alternative="greater").pvalue) if n01 + n10 else 1.0)
        tests[f"gat_dep_vs_{m}"] = t
    out[cond] = dict(table=tab, tests=tests)
json.dump(out, open(ROOT + "/results/phase1/challenge_summary.json", "w"), indent=1)
for cond in out:
    print(f"\n=== condition {cond}: swap both-correct % (mean ± std over seeds) ===")
    print(f"{'model':10s}" + "".join(f"{f[:11]:>14s}" for f in FAMS) + f"{'long-range':>14s}{'unseen(B)':>14s}{'mAP CUB':>13s}  seeds")
    for m, r in out[cond]["table"].items():
        cell = lambda v: f"{v[0]:6.1f}±{v[1]:4.1f}"
        print(f"{m:10s}" + "".join(f"{cell(r[f]):>14s}" for f in FAMS) + f"{cell(r['long_range_avg']):>14s}"
              f"{cell(r['unseen_avg']):>14s}{cell(r['mAP_cub']):>13s}  {r['seeds']}")
    for k, t in out[cond]["tests"].items():
        print(f"  {k}: long-range paired-t p={t.get('long_range_avg_paired_t_p')}, "
              f"McNemar long-range {t['long_range_all']['dep_only']} vs {t['long_range_all']['other_only']} "
              f"p={t['long_range_all']['p']:.2e}, prenominal {t['prenominal']['dep_only']} vs "
              f"{t['prenominal']['other_only']} p={t['prenominal']['p']:.2e}")
