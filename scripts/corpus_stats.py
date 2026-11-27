"""Corpus statistics of the syntax graphs (Section IV-A) and validation of
extracted (colour, part) bindings against CUB attribute annotations (Fig. 3)."""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import sys, json, pickle, collections, random
sys.path.insert(0, ROOT)
import numpy as np
from syngraph.parse import EDGE_TYPES

D = pickle.load(open(ROOT + "/data/cub_graphs.pkl", "rb"))
G, img = D["graphs"], D["img_idx"]
meta = np.load(ROOT + "/data/cub_meta.npz", allow_pickle=True)
Y, C, names = meta["Y"], meta["C"], list(meta["attr_names"])
POS = (Y == 1) & (C >= 3)          # present, rated probably/definitely
NEG = (Y == 0) & (C >= 3)          # absent, rated probably/definitely

S = {}
n = len(G)
S["n_captions"] = n
S["mean_words"] = float(np.mean([len(g["text"].split()) for g in G]))
S["mean_nodes"] = float(np.mean([len(g["words"]) for g in G]))
S["mean_dep_edges"] = float(np.mean([sum(1 for t in g["edge_type"] if t < len(EDGE_TYPES)) for g in G]))
S["mean_nouns"] = float(np.mean([len(g["nouns"]) for g in G]))
S["mean_binding_pairs"] = float(np.mean([len(g["pairs"]) for g in G]))
S["pct_with_pairs"] = 100 * float(np.mean([len(g["pairs"]) > 0 for g in G]))
S["pct_over_77_clip_tokens"] = 100 * float(np.mean([g["n_clip_tokens"] > 77 for g in G]))
S["pct_nodes_unaligned_to_clip"] = 100 * float(np.mean([x < 0 for g in G for x in g["clip_index"]]))

def multi_head(g):
    """caption binds modifiers to >=2 different head nouns with different modifier sets"""
    heads = collections.defaultdict(set)
    for m, h in g["pairs"]:
        heads[g["words"][h]].add(g["words"][m])
    sets = [frozenset(v) for v in heads.values()]
    return len(heads) >= 2 and len(set(sets)) >= 2
S["pct_binding_sensitive"] = 100 * float(np.mean([multi_head(g) for g in G]))

dep = collections.Counter()
for g in G:
    for t in g["edge_type"]:
        if t < len(EDGE_TYPES): dep[EDGE_TYPES[t]] += 1
tot = sum(dep.values())
S["dep_relation_pct"] = {k: round(100 * v / tot, 2) for k, v in dep.most_common()}
heads, mods = collections.Counter(), collections.Counter()
for g in G:
    for m, h in g["pairs"]:
        heads[g["words"][h]] += 1; mods[g["words"][m]] += 1
S["top_heads"] = heads.most_common(20)
S["top_modifiers"] = mods.most_common(20)

# ---------- binding validation against CUB attributes ----------
COLORS = ["blue", "brown", "iridescent", "purple", "rufous", "grey", "yellow", "olive", "green",
          "pink", "orange", "black", "white", "red", "buff"]
CSYN = {"gray": "grey"}
PART = {"crown": ["crown"], "belly": ["belly"], "wing": ["wing"], "breast": ["breast"],
        "throat": ["throat"], "nape": ["nape"], "back": ["back"], "forehead": ["forehead"],
        "bill": ["bill"], "beak": ["bill"], "leg": ["leg"], "foot": ["leg"], "feet": ["leg"],
        "eye": ["eye"], "tail": ["upper_tail", "under_tail"], "underpart": ["underparts"],
        "upperpart": ["upperparts"]}
aidx = {nm: i for i, nm in enumerate(names)}
def attr_ids(part, color):
    return [aidx[f"has_{p}_color::{color}"] for p in PART[part] if f"has_{p}_color::{color}" in aidx]

def colour(w): w = CSYN.get(w, w); return w if w in COLORS else None
def part(w): return w if w in PART else None

def eval_pairs(get_pairs, name):
    tp = fp = 0
    for g, i in zip(G, img):
        for c, p in get_pairs(g):
            ids = attr_ids(p, c)
            if not ids: continue
            if POS[i, ids].any(): tp += 1
            elif NEG[i, ids].all(): fp += 1
    return {"method": name, "pairs_checked": tp + fp, "agree_pct": round(100 * tp / max(tp + fp, 1), 2)}

def dep_pairs(g):
    out = []
    for m, h in g["pairs"]:
        c, p = colour(g["words"][m]), part(g["words"][h])
        if c and p: out.append((c, p))
    return out

def cand(g):
    cs = [(k, colour(w)) for k, w in enumerate(g["words"]) if colour(w)]
    ps = [(k, part(w)) for k, w in enumerate(g["words"]) if part(w)]
    return cs, ps

def nearest_next_pairs(g):   # sequential heuristic: colour -> nearest following part word
    cs, ps = cand(g); out = []
    for k, c in cs:
        nxt = [p for j, p in ps if j > k]
        if nxt: out.append((c, nxt[0]))
    return out

def nearest_any_pairs(g):    # proximity heuristic: colour -> closest part word either side
    cs, ps = cand(g); out = []
    for k, c in cs:
        if ps: out.append((c, min(ps, key=lambda jp: abs(jp[0] - k))[1]))
    return out

def bow_pairs(g):            # bag-of-words: every colour with every part
    cs, ps = cand(g)
    return [(c, p) for _, c in cs for _, p in ps]

rng = random.Random(0)
def shuffled_pairs(g):       # chance: dependency pairs with parts shuffled within caption set
    pr = dep_pairs(g); parts = [p for _, p in bow_pairs(g)] or [None]
    return [(c, rng.choice(parts)) for c, _ in pr if parts[0]]

S["binding_validation"] = [eval_pairs(f, n) for f, n in [
    (dep_pairs, "dependency graph (ours)"), (nearest_next_pairs, "nearest following noun"),
    (nearest_any_pairs, "nearest noun (either side)"), (bow_pairs, "bag-of-words (all colour x part)"),
    (shuffled_pairs, "random part in caption")]]

# subset: binding-sensitive captions only
Gs = [(g, i) for g, i in zip(G, img) if multi_head(g)]
G_all, img_all = G, img
G, img = [g for g, _ in Gs], [i for _, i in Gs]
S["binding_validation_sensitive_subset"] = [eval_pairs(f, n) for f, n in [
    (dep_pairs, "dependency graph (ours)"), (nearest_next_pairs, "nearest following noun"),
    (nearest_any_pairs, "nearest noun (either side)"), (bow_pairs, "bag-of-words (all colour x part)")]]
json.dump(S, open(ROOT + "/results/phase1/corpus_stats.json", "w"), indent=1)
print(json.dumps({k: v for k, v in S.items() if k not in ("top_heads", "top_modifiers", "dep_relation_pct")}, indent=1))
print("top heads", S["top_heads"][:12]); print("top mods", S["top_modifiers"][:12])
print("dep %", S["dep_relation_pct"])
