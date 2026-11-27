"""Relational graph-attention encoder over dependency graphs, plus the
sequence / bag-of-words baselines used in the Objective 1 experiment."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .parse import N_EDGE_TYPES, SELF_EDGE, POS_TAGS


def collate_graphs(graphs, vocab, chain=False, no_edges=False):
    """Flatten a list of graph dicts into one batch.
    chain=True replaces dependency edges by adjacent-word edges (control).
    no_edges=True keeps only self loops (control)."""
    w, p, src, dst, et, batch = [], [], [], [], [], []
    nouns, pairs, clip_idx = [], [], []
    off = 0
    for b, g in enumerate(graphs):
        n = len(g["words"])
        w += [vocab.get(x, 1) for x in g["words"]]
        p += g["pos"]
        batch += [b] * n
        clip_idx += g["clip_index"]
        if no_edges:
            es = [(k, k, SELF_EDGE) for k in range(n)]
        elif chain:
            es = [(k, k, SELF_EDGE) for k in range(n)]
            es += [(k, k + 1, 0) for k in range(n - 1)] + [(k + 1, k, 1) for k in range(n - 1)]
        else:
            es = list(zip(g["edge_src"], g["edge_dst"], g["edge_type"]))
        for s, d, t in es:
            src.append(s + off); dst.append(d + off); et.append(t)
        nouns.append([x + off for x in g["nouns"]])
        pairs.append([(m + off, h + off) for m, h in g["pairs"]])
        off += n
    T = lambda x: torch.tensor(x, dtype=torch.long)
    return {"words": T(w), "pos": T(p), "src": T(src), "dst": T(dst), "etype": T(et),
            "batch": T(batch), "n_graphs": len(graphs), "nouns": nouns, "pairs": pairs,
            "clip_index": T(clip_idx)}


def scatter_softmax(scores, index, n):
    """softmax of scores [E, H] grouped by index [E] (n groups)."""
    dt = scores.dtype
    scores = scores.float()                      # fp32 inside: safe under fp16 autocast
    H = scores.shape[1]
    mx = torch.full((n, H), -1e30, device=scores.device, dtype=scores.dtype)
    mx = mx.scatter_reduce(0, index[:, None].expand(-1, H), scores, "amax", include_self=True)
    ex = (scores - mx[index]).exp()
    den = torch.zeros((n, H), device=scores.device, dtype=scores.dtype).index_add_(0, index, ex)
    return (ex / (den[index] + 1e-9)).to(dt)


class RelGraphAttnLayer(nn.Module):
    def __init__(self, d, heads=4, n_rel=N_EDGE_TYPES, dropout=0.1):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.rel_k = nn.Embedding(n_rel, d)   # relation-aware keys
        self.rel_v = nn.Embedding(n_rel, d)   # relation-aware messages
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, src, dst, etype):
        N, d = h.shape
        x = self.ln1(h)
        q = self.q(x)[dst].view(-1, self.h, self.dk)
        k = (self.k(x)[src] + self.rel_k(etype)).view(-1, self.h, self.dk)
        v = (self.v(x)[src] + self.rel_v(etype)).view(-1, self.h, self.dk)
        a = scatter_softmax((q * k).sum(-1) / math.sqrt(self.dk), dst, N)   # [E,H]
        msg = (a[..., None] * v).reshape(-1, d)
        agg = torch.zeros_like(h).index_add_(0, dst, msg)
        h = h + self.drop(self.o(agg))
        return h + self.drop(self.ff(self.ln2(h)))


class SyntaxGraphEncoder(nn.Module):
    """Objective 1 module: dependency graph -> node embeddings -> per-noun
    syntax tokens (+ one global token)."""
    def __init__(self, vocab_size, d=256, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.word = nn.Embedding(vocab_size, d, padding_idx=0)
        self.pos = nn.Embedding(len(POS_TAGS) + 1, d)
        self.layers = nn.ModuleList(RelGraphAttnLayer(d, heads, dropout=dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.pool = nn.Linear(d, 1)
        self.d = d

    def nodes(self, g):
        h = self.word(g["words"]) + self.pos(g["pos"])
        for layer in self.layers:
            h = layer(h, g["src"], g["dst"], g["etype"])
        return self.ln(h)

    def pooled(self, h, batch, n):
        s = scatter_softmax(self.pool(h), batch, n)                    # [N,1]
        return torch.zeros(n, h.shape[1], device=h.device, dtype=h.dtype).index_add_(0, batch, s * h)

    def forward(self, g, max_tokens=8):
        """Returns tokens [B, max_tokens+1, d] and mask [B, max_tokens+1]."""
        h = self.nodes(g)
        B = g["n_graphs"]
        glob = self.pooled(h, g["batch"], B)
        tok = h.new_zeros(B, max_tokens + 1, self.d)
        mask = torch.zeros(B, max_tokens + 1, dtype=torch.bool, device=h.device)
        tok[:, 0], mask[:, 0] = glob, True
        for b, ns in enumerate(g["nouns"]):
            ns = ns[:max_tokens]
            if ns:
                tok[b, 1:1 + len(ns)] = h[torch.tensor(ns, device=h.device)]
                mask[b, 1:1 + len(ns)] = True
        return tok, mask


class AttributeHead(nn.Module):
    """Objective-1 probe: graph -> 312 CUB part-attributes."""
    def __init__(self, encoder, n_out):
        super().__init__()
        self.enc = encoder
        self.head = nn.Sequential(nn.Linear(encoder.d, encoder.d), nn.GELU(), nn.Dropout(0.2),
                                  nn.Linear(encoder.d, n_out))

    def forward(self, g):
        h = self.enc.nodes(g)
        return self.head(self.enc.pooled(h, g["batch"], g["n_graphs"]))


class BoWHead(nn.Module):
    """Order- and structure-agnostic baseline: mean of word embeddings."""
    def __init__(self, vocab_size, n_out, d=256):
        super().__init__()
        self.word = nn.Embedding(vocab_size, d, padding_idx=0)
        self.pos = nn.Embedding(len(POS_TAGS) + 1, d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, n_out))

    def forward(self, g):
        e, b, n = self.word(g["words"]) + self.pos(g["pos"]), g["batch"], g["n_graphs"]
        s = torch.zeros(n, e.shape[1]).index_add_(0, b, e)
        c = torch.zeros(n).index_add_(0, b, torch.ones_like(b, dtype=torch.float))
        return self.head(s / c[:, None].clamp(min=1))


class BiLSTMHead(nn.Module):
    """Sequential baseline: BiLSTM over the word sequence, attention pooling."""
    def __init__(self, vocab_size, n_out, d=256):
        super().__init__()
        self.word = nn.Embedding(vocab_size, d, padding_idx=0)
        self.pos = nn.Embedding(len(POS_TAGS) + 1, d)
        self.lstm = nn.LSTM(d, d // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.pool = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, n_out))

    def forward(self, g):
        b, n = g["batch"], g["n_graphs"]
        lens = torch.bincount(b, minlength=n)
        seqs = torch.split(self.word(g["words"]) + self.pos(g["pos"]), lens.tolist())
        x = nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
        y, _ = self.lstm(packed)
        y, _ = nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=x.shape[1])
        m = torch.arange(x.shape[1])[None] < lens[:, None]
        s = self.pool(y).squeeze(-1).masked_fill(~m, -1e9).softmax(-1)
        return self.head((s[..., None] * y).sum(1))
