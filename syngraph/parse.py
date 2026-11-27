"""Syntactic feature extraction: caption -> typed dependency graph (Objective 1).

Each caption is normalised (lower-case, single spaces), parsed with spaCy, and
converted to a graph whose nodes are all tokens except punctuation,
determiners, spaces and symbols, and whose edges are typed
dependency relations (plus inverse and self edges). We also extract:
  * noun nodes (entities / bird parts),
  * (modifier, head-noun) binding pairs, including adjectives reached through
    conjunctions ("red and white crown") and copular complements
    ("its crown is red"),
  * for every node, the index of its first CLIP BPE token, so that binding
    pairs can be located in Stable Diffusion's cross-attention maps.
"""
import re
from open_clip.tokenizer import SimpleTokenizer

EDGE_TYPES = ["amod", "compound", "prep", "pobj", "conj", "nsubj", "dobj",
              "acomp", "advmod", "acl", "other"]
# forward (child->head), inverse (head->child) and self loop
N_EDGE_TYPES = 2 * len(EDGE_TYPES) + 1
SELF_EDGE = 2 * len(EDGE_TYPES)
POS_TAGS = ["NOUN", "PROPN", "ADJ", "VERB", "AUX", "ADV", "ADP", "NUM",
            "CCONJ", "PRON", "PART", "SCONJ", "X"]
SKIP_POS = {"PUNCT", "DET", "SPACE", "SYM"}
MAP_DEP = {"amod": "amod", "compound": "compound", "prep": "prep",
           "pobj": "pobj", "conj": "conj", "nsubj": "nsubj",
           "nsubjpass": "nsubj", "dobj": "dobj", "acomp": "acomp",
           "attr": "acomp", "advmod": "advmod", "acl": "acl", "relcl": "acl",
           "npadvmod": "advmod", "nmod": "compound", "appos": "conj"}
MOD_POS = {"ADJ", "VERB", "NOUN", "NUM", "ADV"}

_clip = SimpleTokenizer()


def normalise(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def clip_token_spans(text):
    """Return a list of (char_start, char_end) for every CLIP BPE token of a
    normalised caption, in order (BOS excluded). Mirrors SimpleTokenizer."""
    spans = []
    for m in _clip.pat.finditer(text):
        word = m.group(0)
        btxt = "".join(_clip.byte_encoder[b] for b in word.encode("utf-8"))
        pieces = _clip.bpe(btxt).split(" ")
        for _ in pieces:  # all pieces of a word share the word's span
            spans.append((m.start(), m.end()))
    return spans


def _modifiers(noun):
    """Modifier tokens bound to a head noun."""
    mods = []
    for c in noun.children:
        if c.dep_ in ("amod", "compound", "nmod", "nummod") and c.pos_ in MOD_POS:
            mods.append(c)
            # "red and white crown": white --conj--> red
            mods.extend(cc for cc in c.conjuncts if cc.pos_ in MOD_POS)
    # copular: "its crown is red" / "the wings are black and white"
    if noun.dep_ in ("nsubj", "nsubjpass") and noun.head.lemma_ == "be":
        for c in noun.head.children:
            if c.dep_ in ("acomp", "attr") and c.pos_ in ("ADJ", "NOUN"):
                mods.append(c)
                mods.extend(cc for cc in c.conjuncts if cc.pos_ in MOD_POS)
    # stacked adjectives: "short pointed bill" sometimes parses short->pointed
    for m in list(mods):
        mods.extend(c for c in m.children
                    if c.dep_ in ("amod", "advmod", "compound") and c.pos_ == "ADJ")
    # unique, keep order
    seen, out = set(), []
    for m in mods:
        if m.i not in seen and m.i != noun.i:
            seen.add(m.i)
            out.append(m)
    return out


def caption_to_graph(doc, text):
    """doc: spaCy Doc of the normalised caption `text`."""
    keep = [t for t in doc if t.pos_ not in SKIP_POS]
    idx = {t.i: k for k, t in enumerate(keep)}
    spans = clip_token_spans(text)
    tok_index = []
    for t in keep:
        s, e = t.idx, t.idx + len(t.text)
        j = next((j for j, (a, b) in enumerate(spans) if a < e and b > s), -1)
        tok_index.append(j + 1 if j >= 0 else -1)  # +1 for BOS
    src, dst, et = [], [], []
    for t in keep:
        k = idx[t.i]
        src.append(k); dst.append(k); et.append(SELF_EDGE)
        h = t.head
        if h.i != t.i and h.i in idx:
            r = EDGE_TYPES.index(MAP_DEP.get(t.dep_, "other"))
            src.append(k); dst.append(idx[h.i]); et.append(r)          # child->head
            src.append(idx[h.i]); dst.append(k); et.append(r + len(EDGE_TYPES))
    nouns = [idx[t.i] for t in keep if t.pos_ in ("NOUN", "PROPN")]
    pairs = []
    for t in keep:
        if t.pos_ in ("NOUN", "PROPN"):
            for m in _modifiers(t):
                if m.i in idx:
                    pairs.append((idx[m.i], idx[t.i]))
    return {
        "words": [t.lemma_.lower() if t.pos_ != "ADJ" else t.text.lower() for t in keep],
        "pos": [POS_TAGS.index(t.pos_) if t.pos_ in POS_TAGS else len(POS_TAGS) - 1 for t in keep],
        "edge_src": src, "edge_dst": dst, "edge_type": et,
        "nouns": nouns, "pairs": pairs,
        "clip_index": tok_index, "n_clip_tokens": len(spans) + 2,
    }


def parse_captions(captions, nlp, batch_size=512, n_process=1):
    texts = [normalise(c) for c in captions]
    out = []
    for doc, text in zip(nlp.pipe(texts, batch_size=batch_size, n_process=n_process), texts):
        g = caption_to_graph(doc, text)
        g["text"] = text
        out.append(g)
    return out
