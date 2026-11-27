"""CPU dry run of the SynGraph training pipeline (no GPU, no downloads).

1. Exact trainable-parameter counts on the real SD-1.5 UNet architecture
   (random weights; no download needed).
2. Identity check: with gates at 0 and fresh LoRA, the modified UNet gives the
   same output as the original.
3. Short training of every variant on a small random UNet with the same block
   structure, verifying that losses are finite, gradients reach every
   trainable part, gates move away from 0 and the binding loss decreases.
4. Checkpoint / resume reproducibility.
"""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import sys, json, time, copy, random
sys.path.insert(0, ROOT)
import torch, spacy
from diffusers import UNet2DConditionModel, DDPMScheduler
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from syngraph.parse import parse_captions
from syngraph.encoder import SyntaxGraphEncoder
from syngraph.diffusion import SyntaxAdapter, install_syntax_processors, prepare_unet
from syngraph.train_core import train_step, VARIANTS

LOG = open(ROOT + "/logs/dryrun.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n"); LOG.flush()

SD15 = dict(sample_size=64, in_channels=4, out_channels=4, layers_per_block=2,
            down_block_types=("CrossAttnDownBlock2D",) * 3 + ("DownBlock2D",),
            up_block_types=("UpBlock2D",) + ("CrossAttnUpBlock2D",) * 3,
            block_out_channels=(320, 640, 1280, 1280), cross_attention_dim=768, attention_head_dim=8)
TINY = {**SD15, "sample_size": 32, "block_out_channels": (32, 64, 64, 64), "layers_per_block": 1}
LORA = LoraConfig(r=8, lora_alpha=8, init_lora_weights="gaussian",
                  target_modules=["to_q", "to_k", "to_v", "to_out.0"])

def count(ps): return sum(p.numel() for p in ps)

# ---------------- captions ----------------
COLORS = ["red", "white", "black", "yellow", "blue", "brown", "grey", "orange"]
PARTS = ["crown", "belly", "wings", "breast", "tail", "bill", "throat", "nape"]
def fake_caption(r):
    a, b = r.sample(PARTS, 2); c, d = r.sample(COLORS, 2)
    t = r.choice(["this bird has a {c} {a} and a {d} {b}.", "a small bird with {c} {a} and {d} {b}.",
                  "the {a} of this bird is {c} while its {b} is {d}."])
    return t.format(a=a, b=b, c=c, d=d)
r = random.Random(0)
caps = [fake_caption(r) for _ in range(64)]
nlp = spacy.load("en_core_web_sm", disable=["ner"])
graphs = parse_captions(caps, nlp)
vocab = {"<pad>": 0, "<unk>": 1}
for g in graphs:
    for w in g["words"]: vocab.setdefault(w, len(vocab))
log(f"captions={len(caps)} vocab={len(vocab)} mean_pairs={sum(len(g['pairs']) for g in graphs)/len(graphs):.2f}")
log("example:", graphs[0]["text"], "| pairs:", [(graphs[0]['words'][m], graphs[0]['words'][h]) for m, h in graphs[0]["pairs"]])

def build(cfg, store_len, vocab_size=len(vocab)):
    torch.manual_seed(0)
    unet = UNet2DConditionModel(**cfg)
    gates = prepare_unet(unet, store_len, LORA)
    adapter = SyntaxAdapter(SyntaxGraphEncoder(vocab_size))
    return unet, gates, adapter

# ---------------- 1. parameter counts on real SD-1.5 architecture ----------------
t0 = time.time()
import pickle
_pkg = ROOT + "/data/package.pkl"
V_CUB = len(pickle.load(open(_pkg, "rb"))["vocab"]) if _os.path.exists(_pkg) else 1913   # vocabulary of the trained models
full, gates, adapter_full = build(SD15, 256, vocab_size=V_CUB)
n_unet = count(p for n, p in full.named_parameters() if "lora_" not in n and not n.endswith("gate"))
n_trainable_check = count(p for p in full.parameters() if p.requires_grad)
n_lora = count(p for n, p in full.named_parameters() if "lora_" in n)
n_gate = count(gates.parameters())
n_adp = count(adapter_full.parameters())
n_enc = count(adapter_full.enc.parameters())
pc = dict(unet_frozen=n_unet, lora=n_lora, gates=n_gate, adapter_total=n_adp,
          graph_encoder=n_enc, adapter_proj=n_adp - n_enc,
          trainable_syngraph=n_lora + n_gate + n_adp, trainable_lora_baseline=n_lora,
          cross_attn_layers=len(gates),
          trainable_in_unet_check=n_trainable_check, pct_trainable=100 * (n_lora + n_gate + n_adp) / (n_unet + n_lora + n_gate + n_adp))
log("PARAMS (SD-1.5 architecture):", json.dumps(pc, indent=1))
json.dump(pc, open(ROOT + "/results/diffusion/param_counts.json", "w"), indent=1)
del full, adapter_full
log(f"[{time.time()-t0:.0f}s]")

# ---------------- 2. identity at initialisation ----------------
torch.manual_seed(1)
base = UNet2DConditionModel(**TINY).eval()
mod = copy.deepcopy(base)
prepare_unet(mod, 64, LoraConfig(r=8, lora_alpha=8, target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
mod.eval()
ad = SyntaxAdapter(SyntaxGraphEncoder(len(vocab))).eval()
from syngraph.encoder import collate_graphs
x = torch.randn(4, 4, 32, 32); tt = torch.tensor([10, 200, 500, 900]); c = torch.randn(4, 77, 768)
g = collate_graphs(graphs[:4], vocab); tok, m = ad(g)
with torch.no_grad():
    y0 = base(x, tt, encoder_hidden_states=c).sample
    y1 = mod(x, tt, encoder_hidden_states=c, cross_attention_kwargs=dict(syntax_tokens=tok, syntax_mask=m)).sample
log(f"IDENTITY CHECK: max|base - syngraph(init)| = {(y0-y1).abs().max().item():.2e}  (expected ~0)")

# ---------------- 3. short training of every variant ----------------
sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012)
torch.manual_seed(2)
LAT = torch.randn(64, 4, 32, 32) * 0.8          # stand-in latents
CLIP = torch.randn(64, 77, 768)                 # stand-in CLIP states
UNC = torch.randn(1, 77, 768)
summary = {}
for variant in VARIANTS:
    unet, gates, adapter = build(TINY, 64)
    params = [p for p in unet.parameters() if p.requires_grad] + list(adapter.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3)
    gen = torch.Generator().manual_seed(3)
    hist = []
    t0 = time.time()
    for step in range(60):
        idx = torch.randint(0, 64, (8,), generator=gen)
        loss, mse, bind = train_step(unet, adapter, sched, LAT[idx], CLIP[idx], [graphs[i] for i in idx],
                                     vocab, variant, w_bind=0.5, uncond_state=UNC, generator=gen)
        opt.zero_grad(); loss.backward()
        if step == 0:
            gl = sum(p.grad.abs().sum().item() for n, p in unet.named_parameters() if "lora_" in n and p.grad is not None)
            gg = sum(p.grad.abs().sum().item() for p in gates.parameters() if p.grad is not None)
            ga = sum(p.grad.abs().sum().item() for p in adapter.parameters() if p.grad is not None)
            log(f"[{variant}] grad-norm sums at step 0: lora={gl:.3e} gates={gg:.3e} adapter={ga:.3e}")
        opt.step()
        hist.append((mse.item(), bind.item() if bind is not None else float("nan")))
        if step % 10 == 0 or step == 59:
            log(f"[{variant}] step {step:3d} mse={mse.item():.4f} bind={hist[-1][1]:.4f} "
                f"mean|tanh(gate)|={torch.tanh(torch.cat([p for p in gates.parameters()])).abs().mean().item():.4f}")
    first = lambda k: sum(h[k] for h in hist[:10]) / 10
    last = lambda k: sum(h[k] for h in hist[-10:]) / 10
    summary[variant] = dict(mse_first10=first(0), mse_last10=last(0), bind_first10=first(1), bind_last10=last(1),
                            sec_per_step_cpu=(time.time() - t0) / 60)
    log(f"[{variant}] summary {summary[variant]}")
json.dump(summary, open(ROOT + "/results/diffusion/dryrun_summary.json", "w"), indent=1)

# ---------------- 4. checkpoint / resume ----------------
def run(unet, adapter, gates, opt, gen, n):
    out = []
    for _ in range(n):
        idx = torch.randint(0, 64, (8,), generator=gen)
        loss, mse, _ = train_step(unet, adapter, sched, LAT[idx], CLIP[idx], [graphs[i] for i in idx],
                                  vocab, "syngraph", uncond_state=UNC, generator=gen)
        opt.zero_grad(); loss.backward(); opt.step(); out.append(round(loss.item(), 6))
    return out
unet, gates, adapter = build(TINY, 64)
mk_opt = lambda u, a: torch.optim.AdamW([p for p in u.parameters() if p.requires_grad] + list(a.parameters()), lr=1e-3)
opt = mk_opt(unet, adapter); gen = torch.Generator().manual_seed(9)
run(unet, adapter, gates, opt, gen, 5)
ck = dict(lora=get_peft_model_state_dict(unet), gates=gates.state_dict(), adapter=adapter.state_dict(),
          opt=opt.state_dict(), gen=gen.get_state())
torch.save(ck, "/tmp/ck.pt")
ref = run(unet, adapter, gates, opt, gen, 5)
unet2, gates2, adapter2 = build(TINY, 64)
ck = torch.load("/tmp/ck.pt", weights_only=False)
set_peft_model_state_dict(unet2, ck["lora"]); gates2.load_state_dict(ck["gates"]); adapter2.load_state_dict(ck["adapter"])
opt2 = mk_opt(unet2, adapter2); opt2.load_state_dict(ck["opt"]); gen2 = torch.Generator(); gen2.set_state(ck["gen"])
res = run(unet2, adapter2, gates2, opt2, gen2, 5)
log("RESUME CHECK: continued", ref); log("RESUME CHECK: resumed  ", res)
log("RESUME CHECK:", "PASS" if max(abs(a - b) for a, b in zip(ref, res)) < 1e-4 else "FAIL")
