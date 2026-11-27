"""Fig. 2 (gallery), Fig. 4 (training dynamics) and Fig. 5 (SynGraph-II swap pairs).
Usage: python scripts/make_figures.py RUN_DIR
RUN_DIR holds train_*/history.json and gen_*/ images (PNG from the GPU run or
256-px JPEG from the packed results). Output: figures/
"""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
R = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/run"   # folder with train_*/history.json and gen_*/ images
OUT = ROOT + "/figures"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e"})
def _img(stem):  # generated images are PNG on Drive, 256-px JPEG in the small results zip
    return stem + ".png" if os.path.exists(stem + ".png") else stem + ".jpg"
COL = {"syngraph": "#2a78d6", "abl_no_bind": "#eb6834", "syngraph_v2": "#1baf7a"}
NAME = {"syngraph": "SynGraph-I", "abl_no_bind": r"SynGraph-II w/o $\mathcal{L}_{\mathrm{bind}}$", "syngraph_v2": "SynGraph-II"}
def smooth(x, k=75):
    x = np.asarray(x, float); out = np.full_like(x, np.nan)
    for i in range(len(x)):
        w = x[max(0, i - k + 1): i + 1]; w = w[~np.isnan(w)]
        out[i] = w.mean() if len(w) else np.nan
    return out
fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.55))
for v in ["syngraph", "abl_no_bind", "syngraph_v2"]:
    hf = f"{R}/train_{v}/history.json"
    if not os.path.exists(hf): hf = f"{ROOT}/results/diffusion/training/{v}/history.json"
    h = json.load(open(hf))
    s = [x["step"] for x in h]
    ax[0].plot(s, [x["gate"] for x in h], color=COL[v], lw=1.4, label=NAME[v])
    if v != "abl_no_bind":
        b = [np.nan if x["bind"] is None else x["bind"] for x in h]
        ax[1].plot(s, smooth(b), color=COL[v], lw=1.4)
ax[0].set_xlabel("training step"); ax[0].set_ylabel(r"mean $|\tanh(g_\ell)|$")
ax[1].set_xlabel("training step"); ax[1].set_ylabel(r"$\mathcal{L}_{\mathrm{bind}}$ (moving avg.)")
for a in ax: a.grid(axis="y", color="#e4e3df", lw=0.5); a.set_xlim(0, 1500)
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.55, 1.07))
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.92))
fig.savefig(f"{OUT}/fig_training.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/fig_training.png", dpi=200, bbox_inches="tight")

# gallery: 5 swap prompts drawn at random (seed 0) from the 40 uploaded pairs; same seed in every column
rng = np.random.RandomState(0); pick = sorted(rng.choice(40, 5, replace=False))
models = [("base", "SD 1.5"), ("lora", "LoRA"), ("syngraph", "SynGraph-I"), ("abl_no_bind", "SynGraph-II\n" r"w/o $\mathcal{L}_{\mathrm{bind}}$"), ("syngraph_v2", "SynGraph-II")]
fig, ax = plt.subplots(len(models), 5, figsize=(7.0, 7.0 * len(models) / 5 * 1.0))
for r, (m, lab) in enumerate(models):
    for c, k in enumerate(pick):
        ax[r, c].imshow(Image.open(_img(f"{R}/gen_{m}/swap_{k:03d}_orig"))); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        for s in ax[r, c].spines.values(): s.set_visible(False)
        if c == 0: ax[r, c].set_ylabel(lab, fontsize=9)
        if r == 0: ax[r, c].set_title(f"({chr(97+c)})", fontsize=9)
fig.subplots_adjust(wspace=0.03, hspace=0.03, left=0.05, right=1, top=0.97, bottom=0)
fig.savefig(f"{OUT}/fig_gallery.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/fig_gallery.jpg", dpi=150, bbox_inches="tight")
# swap pairs for version 2
pick2 = pick[:4]
fig, ax = plt.subplots(2, 4, figsize=(3.45, 1.85))
for c, k in enumerate(pick2):
    for r, suf in enumerate(["orig", "swap"]):
        ax[r, c].imshow(Image.open(_img(f"{R}/gen_syngraph_v2/swap_{k:03d}_{suf}"))); ax[r, c].axis("off")
    ax[0, c].set_title(f"({chr(97+c)})", fontsize=8)
fig.text(0.0, 0.73, "original", rotation=90, fontsize=7, va="center"); fig.text(0.0, 0.27, "swapped", rotation=90, fontsize=7, va="center")
fig.subplots_adjust(wspace=0.03, hspace=0.03, left=0.04, right=1, top=0.9, bottom=0)
fig.savefig(f"{OUT}/fig_swap_v2.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/fig_swap_v2.jpg", dpi=200, bbox_inches="tight")
import pickle
P = pickle.load(open(ROOT + "/data/prompt_sets.pkl", "rb"))
json.dump({"pick": [int(k) for k in pick], "prompts": [(P["swap"][k]["text"], P["swap"][k]["swapped_text"]) for k in pick]},
          open(f"{OUT}/gallery_prompts.json", "w"), indent=1)
print(pick); [print(P["swap"][k]["text"], "||", P["swap"][k]["swapped_text"]) for k in pick]
