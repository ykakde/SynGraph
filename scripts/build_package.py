"""Assemble data/package.pkl for the GPU pipeline: vocabulary, pretrained graph
encoder (from obj1_experiment.py, gat_dep seed 0), training captions/graphs and
the evaluation prompt sets (1,000 FID prompts, 600 swap pairs).
"""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import pickle, shutil, os, sys, torch, numpy as np
B = ROOT
D = pickle.load(open(ROOT + "/data/cub_graphs.pkl", "rb"))
meta = np.load(ROOT + "/data/cub_meta.npz", allow_pickle=True)
split = meta["split"]
tr = [k for k, i in enumerate(D["img_idx"]) if split[i] == 1]
enc = ROOT + "/results/phase1/syngraph_encoder_pretrained.pt"
E = torch.load(enc) if os.path.exists(enc) else None
if E is None:   # placeholder vocab for pipeline tests before Objective 1 finishes
    import collections
    cnt = collections.Counter(w for k in tr for w in D["graphs"][k]["words"])
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, c in cnt.items():
        if c >= 2: vocab[w] = len(vocab)
else:
    vocab = E["vocab"]
pkg = dict(vocab=vocab, encoder_state=None if E is None else E["encoder"], paths=list(meta["paths"]),
           train_images=sorted(set(int(D["img_idx"][k]) for k in tr)),
           train_graphs=[D["graphs"][k] for k in tr], train_img_idx=[int(D["img_idx"][k]) for k in tr],
           prompts=pickle.load(open(ROOT + "/data/prompt_sets.pkl", "rb")))
pickle.dump(pkg, open(f"{B}/data/package.pkl", "wb"))
print("package:", len(pkg["train_images"]), "train images,", len(pkg["train_graphs"]), "train captions,",
      "pretrained encoder" if E is not None else "NO pretrained encoder (placeholder)",
      f"{os.path.getsize(f'{B}/data/package.pkl')/1e6:.1f} MB")
