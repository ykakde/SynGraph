"""Prompt sets for image generation on Colab.
  fid_prompts : 1000 TEST captions, 5 images per species (one caption each)
  swap_prompts: 600 swap pairs (original + swapped caption) from the swap test set,
                at most one pair per image, spread over species
Each prompt carries its parsed syntax graph so Colab needs no spaCy.
"""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import pickle, random, json, collections
import numpy as np
random.seed(0)
D = pickle.load(open(ROOT + "/data/cub_graphs.pkl", "rb"))
G, img = D["graphs"], D["img_idx"]
meta = np.load(ROOT + "/data/cub_meta.npz", allow_pickle=True)
split, cls, paths = meta["split"], meta["cls"], meta["paths"]
by_img = collections.defaultdict(list)
for k, i in enumerate(img): by_img[i].append(k)
fid = []
for c in range(1, 201):
    ims = [i for i in np.where((cls == c) & (split == 0))[0]]
    for i in random.sample(ims, 5):
        k = random.choice(by_img[i])
        fid.append(dict(prompt_id=f"fid_{len(fid):04d}", img=int(i), species=int(c), path=str(paths[i]),
                        text=G[k]["text"], graph=G[k]))
swap = pickle.load(open(ROOT + "/data/swap_set.pkl", "rb"))
random.shuffle(swap)
seen, per_cls, sw = set(), collections.Counter(), []
for it in swap:
    c = int(cls[it["img"]])
    if it["img"] in seen or per_cls[c] >= 2: continue
    seen.add(it["img"]); per_cls[c] += 1
    sw.append(dict(prompt_id=f"swap_{len(sw):03d}", img=it["img"], species=c, text=it["text"],
                   graph=G[it["cap_id"]], swapped_text=it["swapped"], swapped_graph=it["swapped_graph"],
                   correct=it["correct"], wrong=it["wrong"], p1=it["p1"], c1=it["c1"], p2=it["p2"], c2=it["c2"]))
    if len(sw) == 200: break
# extension (added later for statistical power): keep the first 200 pairs unchanged and
# append further pairs, one per image, without the per-species cap, up to 600
for it in swap:
    if len(sw) == 600: break
    if it["img"] in seen: continue
    seen.add(it["img"]); c = int(cls[it["img"]])
    sw.append(dict(prompt_id=f"swap_{len(sw):03d}", img=it["img"], species=c, text=it["text"],
                   graph=G[it["cap_id"]], swapped_text=it["swapped"], swapped_graph=it["swapped_graph"],
                   correct=it["correct"], wrong=it["wrong"], p1=it["p1"], c1=it["c1"], p2=it["p2"], c2=it["c2"]))
pickle.dump(dict(fid=fid, swap=sw), open(ROOT + "/data/prompt_sets.pkl", "wb"))
with open(ROOT + "/results/phase1/prompt_sets_preview.txt", "w") as f:
    f.write("# FID prompts (first 10 of %d)\n" % len(fid))
    for p in fid[:10]: f.write(f"{p['prompt_id']}\t{p['path']}\t{p['text']}\n")
    f.write("\n# Swap prompts (first 10 of %d)\n" % len(sw))
    for p in sw[:10]: f.write(f"{p['prompt_id']}\t{p['text']}\n\t-> {p['swapped_text']}\n")
print(len(fid), "fid prompts;", len(sw), "swap pairs; species covered by swap:", len(per_cls))
