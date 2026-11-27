"""SynGraph: inject syntax tokens into Stable Diffusion cross-attention
through a zero-initialised gate, and compute the syntactic binding loss.

Decoupled cross-attention with *shared* projections:
    out = Attn(q, K(c_clip), V(c_clip)) + tanh(g_l) * Attn(q, K(c_syn), V(c_syn))
K and V are the UNet's own (frozen + LoRA) to_k / to_v, so the only new
parameters are one scalar gate g_l per cross-attention layer plus the syntax
adapter. With g_l = 0 the model is exactly the pretrained UNet.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SyntaxAdapter(nn.Module):
    """Graph encoder + projection of its tokens into CLIP's embedding space."""
    def __init__(self, encoder, clip_dim=768, max_tokens=8):
        super().__init__()
        self.enc, self.max_tokens = encoder, max_tokens
        self.proj = nn.Sequential(nn.Linear(encoder.d, clip_dim), nn.GELU(), nn.Linear(clip_dim, clip_dim))
        self.ln = nn.LayerNorm(clip_dim)

    def forward(self, g):
        # the small graph encoder always runs in fp32, even inside fp16 autocast
        dev = g["words"].device.type
        with torch.autocast(device_type=dev, enabled=False):
            tok, mask = self.enc(g, self.max_tokens)
            return self.ln(self.proj(tok.float())), mask


class SyntaxCrossAttnProcessor(nn.Module):
    """Cross-attention processor with a gated syntax branch. Optionally stores
    the CLIP-token attention probabilities (head-averaged) for the binding
    loss when the query length equals `store_len`."""
    def __init__(self, store_len=None):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(1))
        self.store_len = store_len

    @staticmethod
    def _heads(attn, x):
        B, L, _ = x.shape
        return x.view(B, L, attn.heads, -1).transpose(1, 2)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, syntax_tokens=None, syntax_mask=None, attn_store=None, **kw):
        residual = hidden_states
        in_dim = hidden_states.ndim
        if in_dim == 4:
            B, C, H, W = hidden_states.shape
            hidden_states = hidden_states.view(B, C, H * W).transpose(1, 2)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        q = self._heads(attn, attn.to_q(hidden_states))
        k = self._heads(attn, attn.to_k(encoder_hidden_states))
        v = self._heads(attn, attn.to_v(encoder_hidden_states))
        Lq = q.shape[2]
        if attn_store is not None and self.store_len is not None and Lq == self.store_len:
            p = (q @ k.transpose(-1, -2) * attn.scale).float().softmax(-1)      # [B,h,Lq,77]
            attn_store.append(p.mean(1))                                         # [B,Lq,77]
            out = (p.to(v.dtype) @ v)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        if syntax_tokens is not None:
            ks = self._heads(attn, attn.to_k(syntax_tokens.to(q.dtype)))
            vs = self._heads(attn, attn.to_v(syntax_tokens.to(q.dtype)))
            m = syntax_mask[:, None, None, :]                                    # [B,1,1,K]
            o_s = F.scaled_dot_product_attention(q, ks, vs, attn_mask=m)
            o_s = o_s * syntax_mask.any(-1).view(-1, 1, 1, 1)                    # rows w/o syntax -> 0
            out = out + torch.tanh(self.gate).to(out.dtype) * o_s
        out = out.transpose(1, 2).reshape(q.shape[0], Lq, -1)
        out = attn.to_out[1](attn.to_out[0](out))
        if in_dim == 4:
            out = out.transpose(-1, -2).reshape(B, C, H, W)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


class _SelfAttnProcessor:
    """Default self-attention; silently drops the syntax kwargs."""
    def __init__(self):
        from diffusers.models.attention_processor import AttnProcessor2_0
        self.p = AttnProcessor2_0()

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, syntax_tokens=None, syntax_mask=None, attn_store=None):
        return self.p(attn, hidden_states, encoder_hidden_states, attention_mask, temb)


def install_syntax_processors(unet, store_len):
    """Replace every cross-attention (attn2) processor; returns ModuleDict of
    the new processors (holds the trainable gates)."""
    procs, new = {}, nn.ModuleDict()
    for name in unet.attn_processors:
        if name.endswith("attn2.processor"):
            p = SyntaxCrossAttnProcessor(store_len)
            procs[name] = p
            new[name.replace(".", "_")] = p
        else:
            procs[name] = _SelfAttnProcessor()
    unet.set_attn_processor(procs)
    return new


def prepare_unet(unet, store_len, lora_config):
    """Freeze UNet, install syntax processors, add LoRA. Order matters: PEFT's
    add_adapter freezes every non-LoRA parameter, so gates are re-enabled
    afterwards. Returns the gates ModuleDict."""
    unet.requires_grad_(False)
    gates = install_syntax_processors(unet, store_len)
    unet.add_adapter(lora_config)
    gates.requires_grad_(True)
    return gates


def _js(p, q, eps=1e-8):
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * ((a + eps) / (b + eps)).log()).sum(-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


WHOLE_OBJECT = {"bird", "birds", "body", "animal", "species", "one", "it"}


def binding_loss(attn_store, graphs, margin=0.5, neg_weight=1.0, max_len=77, valid=None, exclude_neg=None):
    """Syntactic binding loss on stored cross-attention maps.
    For each (modifier, head-noun) pair: pull the modifier's spatial attention
    distribution towards its head noun's (JS divergence), and push it away
    from other nouns in the caption (hinge on JS).
    valid: optional per-sample booleans (e.g. timestep < t_max); False -> sample skipped.
    exclude_neg: words never used as negatives (v2: whole-object nouns such as 'bird',
    whose region contains every part and must not compete with them)."""
    if not attn_store:
        return None
    A = torch.stack(attn_store, 0).mean(0)                         # [B,Lq,77]
    A = A / (A.sum(1, keepdim=True) + 1e-8)                        # spatial distribution per token
    pos_terms, neg_terms = [], []
    for b, g in enumerate(graphs):
        if valid is not None and not valid[b]:
            continue
        ci = g["clip_index"]
        ok = lambda i: 0 < ci[i] < max_len - 1
        nouns = [n for n in g["nouns"] if ok(n)]
        for m, h in g["pairs"]:
            if not (ok(m) and ok(h)):
                continue
            pm, ph = A[b, :, ci[m]], A[b, :, ci[h]]
            pos_terms.append(_js(pm, ph))
            for o in nouns:
                if o != h and g["words"][o] != g["words"][h] and not (exclude_neg and g["words"][o] in exclude_neg):
                    neg_terms.append(F.relu(margin - _js(pm, A[b, :, ci[o]])))
    if not pos_terms:
        return None
    loss = torch.stack(pos_terms).mean()
    if neg_terms:
        loss = loss + neg_weight * torch.stack(neg_terms).mean()
    return loss
