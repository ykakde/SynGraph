"""Attribute-swap test set (label-free test of syntactic binding).

From TEST-split captions, keep those whose dependency parse binds two
different CUB colours c1, c2 to two different CUB parts p1, p2, where the
image annotations confirm (p1,c1),(p2,c2) present and (p1,c2),(p2,c1) absent.
The swapped caption exchanges the two colour words, so the correct binding
flips while the bag of words is unchanged.
"""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import sys, re, json, pickle, random
sys.path.insert(0, ROOT); sys.path.insert(0, _os.path.join(ROOT, "scripts"))
import numpy as np, spacy
from syngraph.parse import parse_captions

D = pickle.load(open(ROOT + "/data/cub_graphs.pkl", "rb"))
G, img = D["graphs"], D["img_idx"]
meta = np.load(ROOT + "/data/cub_meta.npz", allow_pickle=True)
Y, C, split, names = meta["Y"], meta["C"], meta["split"], list(meta["attr_names"])
POS = (Y == 1) & (C >= 3); NEG = (Y == 0) & (C >= 3)
aidx = {nm: i for i, nm in enumerate(names)}
COLORS = {"blue", "brown", "purple", "rufous", "grey", "yellow", "olive", "green", "pink", "orange",
          "black", "white", "red", "buff"}
PART = {"crown": "crown", "belly": "belly", "wing": "wing", "breast": "breast", "throat": "throat",
        "nape": "nape", "back": "back", "forehead": "forehead", "bill": "bill", "beak": "bill",
        "leg": "leg", "foot": "leg", "feet": "leg", "eye": "eye"}

def aid(p, c): return aidx.get(f"has_{p}_color::{c}")

items = []
for k, (g, i) in enumerate(zip(G, img)):
    if split[i] != 0: continue
    pr = {}
    for m, h in g["pairs"]:
        c, p = g["words"][m], PART.get(g["words"][h])
        if c in COLORS and p: pr.setdefault(p, set()).add(c)
    single = [(p, next(iter(cs))) for p, cs in pr.items() if len(cs) == 1]
    if len(single) < 2: continue
    (p1, c1), (p2, c2) = single[:2]
    if c1 == c2 or p1 == p2: continue
    words = re.findall(r"[a-z]+", g["text"])
    if words.count(c1) != 1 or words.count(c2) != 1: continue
    a11, a22, a12, a21 = aid(p1, c1), aid(p2, c2), aid(p1, c2), aid(p2, c1)
    if None in (a11, a22, a12, a21): continue
    if not (POS[i, a11] and POS[i, a22] and NEG[i, a12] and NEG[i, a21]): continue
    swapped = re.sub(rf"\b({c1}|{c2})\b", lambda m: c2 if m.group(1) == c1 else c1, g["text"])
    items.append(dict(cap_id=k, img=int(i), text=g["text"], swapped=swapped,
                      correct=[a11, a22], wrong=[a12, a21], p1=p1, c1=c1, p2=p2, c2=c2))
nlp = spacy.load("en_core_web_sm", disable=["ner"])
sg = parse_captions([it["swapped"] for it in items], nlp, batch_size=500)
for it, g in zip(items, sg): it["swapped_graph"] = g
pickle.dump(items, open(ROOT + "/data/swap_set.pkl", "wb"))
print(f"swap-test items: {len(items)} from {len(set(it['img'] for it in items))} test images")
for it in items[:5]: print(" ", it["text"], "  ->  ", it["swapped"])
