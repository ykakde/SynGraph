"""Fig. 3 (binding-pair validation) and Fig. 6 (precision/recall and density/coverage).
Inputs: results/eval_metrics.json, results/corpus_stats.json. Output: figures/
"""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = ROOT + "/figures"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
e = json.load(open(ROOT + "/results/diffusion/eval_metrics.json"))["models"]
M = [("base", "SD 1.5", "#2a78d6"), ("lora", "LoRA", "#eb6834"), ("syngraph", "SynGraph-I", "#1baf7a"),
     ("abl_no_bind", r"SynGraph-II w/o $\mathcal{L}_{\mathrm{bind}}$", "#9c5fd6"), ("syngraph_v2", "SynGraph-II", "#d4a017")]
# F1: fidelity-diversity scatter
fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.75))
off = {"base": (4, -9), "lora": (4, 3), "syngraph": (4, 2), "abl_no_bind": (-4, 5), "syngraph_v2": (4, -8)}
for k, lab, c in M:
    r = e[k]
    for a, (x, y) in zip(ax, [(r["recall"], r["precision"]), (r["coverage"], r["density"])]):
        a.scatter(x, y, s=34, color=c, edgecolor="white", linewidth=1.2, zorder=3, label=lab)
for a, (xl, yl) in zip(ax, [("recall", "precision"), ("coverage", "density")]):
    a.set_xlabel(xl); a.set_ylabel(yl); a.grid(color="#e4e3df", lw=0.5); a.set_axisbelow(True)
for k, lab, c in M:
    r = e[k]; short = {"base": "SD", "lora": "LoRA", "syngraph": "I", "abl_no_bind": "II w/o", "syngraph_v2": "II"}[k]
    o0 = {"base": (4, -9), "lora": (4, 3), "syngraph": (4, 2), "abl_no_bind": (-2, 5), "syngraph_v2": (4, -9)}[k]
    o1 = {"base": (-5, 3), "lora": (-5, 3), "syngraph": (4, 2), "abl_no_bind": (-5, 3), "syngraph_v2": (5, -9)}[k]
    for a, xy, (dx, dy) in [(ax[0], (r["recall"], r["precision"]), o0), (ax[1], (r["coverage"], r["density"]), o1)]:
        a.annotate(short, xy, xytext=(dx, dy), textcoords="offset points", fontsize=6.5, ha="right" if dx < 0 else "left", color="#0b0b0b")
ax[0].set_xlim(0.235, 0.335); ax[0].set_ylim(0.2, 0.74); ax[1].set_xlim(0.12, 0.42); ax[1].set_ylim(0.15, 0.95)
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=6.3,
           bbox_to_anchor=(0.53, 1.13), handletextpad=0.2, columnspacing=0.8)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.88))
fig.savefig(f"{OUT}/fig_prdc.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/fig_prdc.png", dpi=220, bbox_inches="tight")
# F2: binding-pair validation
v = json.load(open(ROOT + "/results/phase1/corpus_stats.json"))["binding_validation"]
lab = {"dependency graph (ours)": "Dependency graph (ours)", "nearest following noun": "Nearest following noun",
       "nearest noun (either side)": "Nearest noun (either side)", "random part in caption": "Random part in caption",
       "bag-of-words (all colour x part)": "Bag-of-words (all pairs)"}
v = sorted(v, key=lambda d: d["agree_pct"])
fig, a = plt.subplots(figsize=(3.45, 1.35))
y = np.arange(len(v))
cols = ["#2a78d6" if "dependency" in d["method"] else "#c3c2b7" for d in v]
a.barh(y, [d["agree_pct"] for d in v], color=cols, height=0.62, edgecolor="white", linewidth=2)
for i, d in enumerate(v):
    a.text(d["agree_pct"] + 0.8, i, f'{d["agree_pct"]:.1f}%', va="center", fontsize=7, color="#0b0b0b")
a.set_yticks(y); a.set_yticklabels([lab[d["method"]] for d in v], fontsize=7)
a.set_xlabel("agreement with CUB part annotations (%)"); a.set_xlim(0, 75)
a.grid(axis="x", color="#e4e3df", lw=0.5); a.set_axisbelow(True); a.tick_params(axis="y", length=0)
fig.tight_layout(pad=0.3)
fig.savefig(f"{OUT}/fig_binding_validation.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/fig_binding_validation.png", dpi=220, bbox_inches="tight")
print("ok")
