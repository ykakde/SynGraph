"""Parse all 117,880 CUB captions into typed dependency graphs.

Usage: python scripts/parse_corpus.py /path/to/text_c10
(the caption folder of Reed et al. 2016; default: data/text_c10)
Output: data/cub_graphs.pkl
"""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import sys, time, pickle, os
sys.path.insert(0, ROOT)
import numpy as np, spacy
from syngraph.parse import parse_captions

CAPS = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/data/text_c10"
meta = np.load(ROOT + "/data/cub_meta.npz", allow_pickle=True)
paths = meta["paths"]
caps, img_idx = [], []
for i, p in enumerate(paths):
    f = os.path.join(CAPS, p.replace(".jpg", ".txt"))
    lines = [l.strip() for l in open(f, encoding="utf-8", errors="ignore") if l.strip()]
    caps += lines
    img_idx += [i] * len(lines)
print(f"{len(caps)} captions from {len(paths)} images", flush=True)
nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"] if False else ["ner"])
t0 = time.time()
graphs = parse_captions(caps, nlp, batch_size=1000, n_process=2)
print(f"parsed in {time.time()-t0:.0f}s", flush=True)
pickle.dump({"graphs": graphs, "img_idx": np.array(img_idx)}, open(ROOT + "/data/cub_graphs.pkl", "wb"))
