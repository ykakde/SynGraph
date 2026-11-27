"""Syntactic challenge set + training augmentation.

TEST: every annotation-verified swap item (p1,c1),(p2,c2) of a TEST image is
rewritten into several construction families; each also gets its swapped
version (colours exchanged). A rewrite is kept only if spaCy's parse recovers
exactly the intended bindings (c1->p1, c2->p2), so the test never assumes a
correct parse.
TRAIN augmentation: the same procedure on TRAIN images, but only for the
'copular' family (used in condition B; the other families stay unseen).
"""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import sys, re, json, pickle, random, collections
sys.path.insert(0, ROOT)
import numpy as np, spacy
from syngraph.parse import parse_captions

random.seed(0)
NOUN = {"crown": "crown", "belly": "belly", "wing": "wings", "breast": "breast", "throat": "throat",
        "nape": "nape", "back": "back", "forehead": "forehead", "bill": "bill", "leg": "legs", "eye": "eyes"}
LEMMA = {"wings": "wing", "legs": "leg", "eyes": "eye"}
SHAPE = {"crown": "small", "belly": "round", "wings": "long", "breast": "full", "throat": "narrow", "nape": "short",
         "back": "broad", "forehead": "flat", "bill": "pointed", "legs": "thin", "eyes": "small"}
be = lambda n: "are" if n.endswith("s") else "is"
def A(noun_phrase, head):            # indefinite article agreeing with number and first sound
    if head.endswith("s"): return noun_phrase
    return ("an " if noun_phrase[0] in "aeiou" else "a ") + noun_phrase

T = {  # family: template(p1, c1, p2, c2) ; long-range unless noted
    "prenominal": lambda a, x, b, y: f"this bird has {A(x + ' ' + a, a)} and {A(y + ' ' + b, b)}.",                  # in-distribution control
    "copular":    lambda a, x, b, y: f"the {a} of this bird {be(a)} {x} and its {b} {be(b)} {y}.",
    "relative":   lambda a, x, b, y: f"this bird has {A(a, a)} that {be(a)} {x} and {A(b, b)} that {be(b)} {y}.",
    "whose":      lambda a, x, b, y: f"a small bird whose {a} {be(a)} {x} and whose {b} {be(b)} {y}.",
    "contrast":   lambda a, x, b, y: f"the {a} {be(a)} {x}, while the {b} of the bird {be(b)} {y}.",
    "distractor": lambda a, x, b, y: f"this bird has {A(x + ', ' + SHAPE[a] + ' and slightly curved ' + a, a)} and {A(y + ', ' + SHAPE[b] + ' ' + b, b)}.",
}
HELDOUT = ["relative", "whose", "contrast", "distractor"]

from syngraph.parse import EDGE_TYPES
ACOMP, ACL = EDGE_TYPES.index("acomp"), EDGE_TYPES.index("acl")
def pairs_with_relcl(g):
    """parser pairs + relative-clause bindings: adj --acomp--> be --acl/relcl--> noun"""
    P = {(m, h) for m, h in g["pairs"]}
    fwd = [(s, d, t) for s, d, t in zip(g["edge_src"], g["edge_dst"], g["edge_type"]) if t < len(EDGE_TYPES)]
    for a, v, t in fwd:
        if t == ACOMP:
            for v2, n, t2 in fwd:
                if v2 == v and t2 == ACL: P.add((a, n))
    return P

def recovered(g, c1, p1, c2, p2):
    got = {(g["words"][m], LEMMA.get(g["words"][h], g["words"][h])) for m, h in pairs_with_relcl(g)}
    want = {(c1, LEMMA.get(p1, p1)), (c2, LEMMA.get(p2, p2))}
    wrong = {(c1, LEMMA.get(p2, p2)), (c2, LEMMA.get(p1, p1))}
    return want <= got and not (wrong & got)

ALL = []
def make(items, families, nlp):
    texts, meta = [], []
    for it in items:
        a, b = NOUN[it["p1"]], NOUN[it["p2"]]
        for fam in families:
            texts += [T[fam](a, it["c1"], b, it["c2"]), T[fam](a, it["c2"], b, it["c1"])]
            meta.append((it, fam))
    gs = parse_captions(texts, nlp, batch_size=1000)
    out, stats = [], collections.Counter()
    for k, (it, fam) in enumerate(meta):
        go, gw = gs[2 * k], gs[2 * k + 1]
        a = it["p1"]; b = it["p2"]
        ok = recovered(go, it["c1"], a, it["c2"], b) and recovered(gw, it["c2"], a, it["c1"], b)
        stats[(fam, ok)] += 1
        ALL.append(dict(it, family=fam, parse_ok=ok, text=go["text"], graph=go, swapped=gw["text"], swapped_graph=gw))
        if ok:
            out.append(dict(it, family=fam, text=go["text"], graph=go, swapped=gw["text"], swapped_graph=gw))
    return out, stats

nlp = spacy.load("en_core_web_sm", disable=["ner"])
# ---- test items (from the annotation-verified swap set) ----
swap = pickle.load(open(ROOT + "/data/swap_set.pkl", "rb"))
test_items = [dict(img=s["img"], p1=s["p1"], c1=s["c1"], p2=s["p2"], c2=s["c2"], correct=s["correct"], wrong=s["wrong"])
              for s in swap if s["p1"] in NOUN and s["p2"] in NOUN]
test, st = make(test_items, list(T), nlp)
pickle.dump(ALL, open(ROOT + "/data/challenge_unfiltered.pkl", "wb"))
# ---- train augmentation items (same verification, TRAIN images, copular family only) ----
D = pickle.load(open(ROOT + "/data/cub_graphs.pkl", "rb"))
G, img = D["graphs"], D["img_idx"]
meta = np.load(ROOT + "/data/cub_meta.npz", allow_pickle=True)
Y, C, split, names = meta["Y"], meta["C"], meta["split"], list(meta["attr_names"])
POS = (Y == 1) & (C >= 3); NEG = (Y == 0) & (C >= 3)
aidx = {nm: i for i, nm in enumerate(names)}
COL = {"blue", "brown", "purple", "rufous", "grey", "yellow", "olive", "green", "pink", "orange", "black", "white", "red", "buff"}
PART = {"crown": "crown", "belly": "belly", "wing": "wing", "breast": "breast", "throat": "throat", "nape": "nape",
        "back": "back", "forehead": "forehead", "bill": "bill", "beak": "bill", "leg": "leg", "foot": "leg", "eye": "eye"}
aid = lambda p, c: aidx.get(f"has_{p}_color::{c}")
tr_items = []
for k, (g, i) in enumerate(zip(G, img)):
    if split[i] != 1: continue
    pr = {}
    for m, h in g["pairs"]:
        c, p = g["words"][m], PART.get(g["words"][h])
        if c in COL and p: pr.setdefault(p, set()).add(c)
    single = [(p, next(iter(cs))) for p, cs in pr.items() if len(cs) == 1]
    if len(single) < 2: continue
    (p1, c1), (p2, c2) = single[:2]
    ids = [aid(p1, c1), aid(p2, c2), aid(p1, c2), aid(p2, c1)]
    if c1 == c2 or p1 == p2 or None in ids: continue
    if POS[i, ids[0]] and POS[i, ids[1]] and NEG[i, ids[2]] and NEG[i, ids[3]]:
        tr_items.append(dict(img=int(i), p1=p1, c1=c1, p2=p2, c2=c2))
uniq = {(t["img"], t["p1"], t["c1"], t["p2"], t["c2"]): t for t in tr_items}
tr_items = list(uniq.values())
train_aug, st_tr = make(tr_items, ["copular"], nlp)
pickle.dump(dict(test=test, train_aug=train_aug, heldout=HELDOUT, families=list(T)),
            open(ROOT + "/data/challenge_set.pkl", "wb"))
lines = ["# Syntactic challenge set", f"test source items: {len(test_items)}"]
for fam in T:
    kept, drop = st[(fam, True)], st[(fam, False)]
    ex = next(x for x in test if x["family"] == fam)
    lines.append(f"{fam:11s} kept {kept:5d} / {kept+drop:5d} ({100*kept/(kept+drop):.1f}%)  e.g. '{ex['text']}'  ->  '{ex['swapped']}'")
lines.append(f"train augmentation (copular, TRAIN images): {len(train_aug)} items kept of {len(tr_items)}")
open(ROOT + "/logs/challenge_set.log", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
