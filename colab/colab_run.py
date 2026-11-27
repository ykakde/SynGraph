"""SynGraph GPU pipeline (Google Colab, one NVIDIA T4). Stages, each resumable,
with all outputs in --out (a Google Drive folder by default):
  prep      : crop CUB images around the bird, encode training latents with the
              SD 1.5 VAE, check caption/tokenizer alignment
  time      : (optional) measure seconds per training step
  train V   : train variant V for 1,500 steps (Table I settings)
  generate V: 1,000 FID prompts + 600 swap pairs, 4-step LCM-LoRA sampling,
              identical seeds for every model (paired comparisons)
  features  : Inception-v3 pool features and logits for the real test images
              and for every generated set (recomputed if images were added)
  pack      : zip logs, histories, metrics, trained weights and features
Variants (paper name -> code name):
  SD 1.5 (no adaptation)            base       (generate only)
  LoRA baseline                     lora
  SynGraph-I                        syngraph
  SynGraph-II w/o L_bind (ablation) abl_no_bind
  SynGraph-II                       syngraph_v2
Usage: python colab_run.py STAGE [VARIANT] [--out DIR] [--cub DIR] [--dry]
--dry runs every stage on tiny random networks on CPU (tests the pipeline logic).
"""
import os, sys, json, time, math, random, pickle, argparse, glob, shutil, zipfile
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # repository root
sys.path.insert(0, ROOT)
from syngraph.encoder import SyntaxGraphEncoder
from syngraph.diffusion import SyntaxAdapter, prepare_unet
from syngraph.train_core import train_step, VARIANTS
from syngraph.sampling import generate

ap = argparse.ArgumentParser()
ap.add_argument("stage"); ap.add_argument("variant", nargs="?", default=None)
ap.add_argument("--dry", action="store_true")
ap.add_argument("--out", default=os.environ.get("SG_OUT", "/content/drive/MyDrive/syngraph_run"))
ap.add_argument("--cub", default=os.environ.get("SG_CUB", "/content/CUB_200_2011"))
ap.add_argument("--train_minutes", type=float, default=float(os.environ.get("SG_TRAIN_MIN", 35)))
ap.add_argument("--max_steps", type=int, default=1500)
ap.add_argument("--batch", type=int, default=2); ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--w_bind", type=float, default=0.05)
ap.add_argument("--n_fid", type=int, default=1000); ap.add_argument("--n_swap", type=int, default=600)
ap.add_argument("--gen_steps", type=int, default=4); ap.add_argument("--guidance", type=float, default=1.5)
A = ap.parse_args()
DRY = A.dry
OUT = A.out if not DRY else "/tmp/sg_dry_out"
os.makedirs(OUT, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float16 if DEV == "cuda" else torch.float32
RES = 512 if not DRY else 64
LAT = RES // 8
STORE_LEN = (LAT // 4) ** 2           # 16x16 cross-attention maps at 512 px
SD_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LCM_ID = "latent-consistency/lcm-lora-sdv1-5"
LOGF = open(os.path.join(OUT, f"log_{A.stage}{'_' + A.variant if A.variant else ''}.txt"), "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()

PKG = pickle.load(open(os.path.join(ROOT, "data", "package.pkl"), "rb"))
VOCAB = PKG["vocab"]

# ------------------------------------------------------------------ models
_TOKENIZER = None
def load_models():
    from transformers import CLIPTextModel, CLIPTextConfig
    from diffusers import UNet2DConditionModel, AutoencoderKL, DDPMScheduler, LCMScheduler
    if DRY:
        from open_clip.tokenizer import SimpleTokenizer
        st = SimpleTokenizer()
        def tok(texts):
            ids = []
            for t in texts:
                x = [49406] + st.encode(t)[:75] + [49407]
                ids.append(x + [49407] * (77 - len(x)))
            return torch.tensor(ids)
        torch.manual_seed(0)
        te = CLIPTextModel(CLIPTextConfig(hidden_size=768, intermediate_size=512, num_hidden_layers=2,
                                          num_attention_heads=8, max_position_embeddings=77))
        unet = UNet2DConditionModel(sample_size=LAT, in_channels=4, out_channels=4, layers_per_block=1,
                                    down_block_types=("CrossAttnDownBlock2D",) * 3 + ("DownBlock2D",),
                                    up_block_types=("UpBlock2D",) + ("CrossAttnUpBlock2D",) * 3,
                                    block_out_channels=(32, 64, 64, 64), cross_attention_dim=768, attention_head_dim=8)
        vae = AutoencoderKL(block_out_channels=(32, 32, 32, 32), down_block_types=("DownEncoderBlock2D",) * 4,
                            up_block_types=("UpDecoderBlock2D",) * 4, latent_channels=4, norm_num_groups=32)
        cfg = dict(num_train_timesteps=1000, beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012)
        return tok, te, unet, vae, DDPMScheduler(**cfg), LCMScheduler(**cfg)
    from transformers import CLIPTokenizer
    global _TOKENIZER
    T = _TOKENIZER = CLIPTokenizer.from_pretrained(SD_ID, subfolder="tokenizer")
    tok = lambda texts: T(texts, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
    te = CLIPTextModel.from_pretrained(SD_ID, subfolder="text_encoder", torch_dtype=DT)
    unet = UNet2DConditionModel.from_pretrained(SD_ID, subfolder="unet", torch_dtype=DT)
    vae = AutoencoderKL.from_pretrained(SD_ID, subfolder="vae", torch_dtype=DT)
    sch = DDPMScheduler.from_pretrained(SD_ID, subfolder="scheduler")
    return tok, te, unet, vae, sch, LCMScheduler.from_pretrained(SD_ID, subfolder="scheduler")

@torch.no_grad()
def encode_text(tok, te, texts):
    return te(tok(texts).to(DEV))[0].to(DT)

def lora_config():
    from peft import LoraConfig
    return LoraConfig(r=8, lora_alpha=8, init_lora_weights="gaussian",
                      target_modules=["to_q", "to_k", "to_v", "to_out.0"])

def new_adapter(no_pretrain=False):
    enc = SyntaxGraphEncoder(len(VOCAB))
    if not no_pretrain and PKG.get("encoder_state") is not None:
        enc.load_state_dict(PKG["encoder_state"])
    return SyntaxAdapter(enc)

# ------------------------------------------------------------------ data
def crop_image(path, box):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    W, H = im.size
    x, y, w, h = box
    cx, cy, r = x + w / 2, y + h / 2, max(w, h) * 0.75      # square crop, 1.5x the longer bbox side
    l, t, rr, b = max(0, cx - r), max(0, cy - r), min(W, cx + r), min(H, cy + r)
    return im.crop((int(l), int(t), int(rr), int(b))).resize((RES, RES), Image.BICUBIC)

def real_image(i):
    if DRY:
        rng = np.random.RandomState(i)
        from PIL import Image
        return Image.fromarray((rng.rand(RES, RES, 3) * 255).astype(np.uint8))
    return crop_image(os.path.join(A.cub, "images", PKG["paths"][i]), bboxes()[i])

_BB = None
def bboxes():
    global _BB
    if _BB is None:   # CUB bounding_boxes.txt: <image_id> <x> <y> <width> <height>
        _BB = [list(map(float, l.split()[1:])) for l in open(os.path.join(A.cub, "bounding_boxes.txt"))]
    return _BB

# ------------------------------------------------------------------ stages
def stage_prep():
    f = os.path.join(OUT, "latents_train.pt")
    if os.path.exists(f):
        log("latents exist, skipping"); return
    tok, te, unet, vae, *_ = load_models()
    vae.to(DEV); te.to(DEV)
    # tokenizer alignment check: our clip_index assumes OpenAI BPE ids
    from open_clip.tokenizer import SimpleTokenizer
    st = SimpleTokenizer(); caps = [g["text"] for g in PKG["train_graphs"][:2000]]
    ids = tok(caps)
    agree = np.mean([ids[k, 1:1 + len(st.encode(c))].tolist() == st.encode(c)[:76] for k, c in enumerate(caps)])
    log(f"tokenizer alignment with parser indices: {100*agree:.2f}% of 2000 captions")
    imgs = PKG["train_images"] if not DRY else PKG["train_images"][:16]
    lat = []
    t0 = time.time()
    for s in range(0, len(imgs), 16):
        x = torch.stack([torch.from_numpy(np.asarray(real_image(i))).permute(2, 0, 1) for i in imgs[s:s + 16]])
        x = (x.float() / 127.5 - 1).to(DEV, DT)
        with torch.no_grad():
            lat.append((vae.encode(x).latent_dist.mean * vae.config.scaling_factor).to(torch.float16).cpu())
        if s % 1600 == 0: log(f"encoded {s}/{len(imgs)} images ({time.time()-t0:.0f}s)")
    torch.save({"img": list(imgs), "lat": torch.cat(lat)}, f)
    log(f"saved {len(imgs)} latents in {time.time()-t0:.0f}s")

def build_trainable(variant, unet):
    gates = prepare_unet(unet, STORE_LEN, lora_config())
    gates.to(DEV)                                   # gates are created after unet.to(DEV)
    for n, p in unet.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    adapter = new_adapter(no_pretrain=False).to(DEV) if VARIANTS[variant]["syntax"] else None
    return gates, adapter

def stage_train(variant, measure_only=False):
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    vdir = os.path.join(OUT, "train_" + variant); os.makedirs(vdir, exist_ok=True)
    if os.path.exists(os.path.join(vdir, "final.pt")) and not measure_only:
        log(f"{variant}: already trained"); return
    tok, te, unet, vae, sched, _ = load_models()
    te.to(DEV); unet.to(DEV); del vae
    gates, adapter = build_trainable(variant, unet)
    L = torch.load(os.path.join(OUT, "latents_train.pt"))
    pos = {i: k for k, i in enumerate(L["img"])}
    caps = [(pos[i], g) for i, g in zip(PKG["train_img_idx"], PKG["train_graphs"]) if i in pos]
    uncond = encode_text(tok, te, [""])
    groups = [{"params": [p for n, p in unet.named_parameters() if p.requires_grad and "lora_" in n], "lr": 1e-4},
              {"params": list(gates.parameters()), "lr": 5e-3}]
    if adapter is not None: groups.append({"params": list(adapter.parameters()), "lr": 1e-4})
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    V2 = VARIANTS[variant].get("v2", False)
    syn_params = list(gates.parameters()) + (list(adapter.parameters()) if adapter is not None else [])
    scaler = torch.amp.GradScaler(enabled=(DEV == "cuda"))
    rng = random.Random(0); gen = torch.Generator(device=DEV).manual_seed(0)
    budget_f = os.path.join(OUT, "step_budget.json")
    steps = A.max_steps                      # 1,500 steps for every model in the paper
    if DRY: steps = 6
    start, hist = 0, []
    ck = os.path.join(vdir, "ckpt.pt")
    if os.path.exists(ck) and not measure_only:
        S = torch.load(ck, weights_only=False)
        set_peft_model_state_dict(unet, S["lora"]); gates.load_state_dict(S["gates"])
        if adapter is not None: adapter.load_state_dict(S["adapter"])
        opt.load_state_dict(S["opt"]); scaler.load_state_dict(S["scaler"])
        rng.setstate(S["rng"]); gen.set_state(S["gen"]); start, hist = S["step"], S["hist"]
        log(f"{variant}: resumed at step {start}")
    t0 = time.time()
    n_meas = 12 if measure_only else 0
    for step in range(start, n_meas or steps):
        for _ in range(A.accum):
            pick = [caps[rng.randrange(len(caps))] for _ in range(A.batch)]
            lat = L["lat"][[p for p, _ in pick]].to(DEV, torch.float32)
            gr = [g for _, g in pick]
            clip = encode_text(tok, te, [g["text"] for g in gr]).float()
            if V2:
                # v2: denoising loss trains everything; binding loss trains ONLY the syntax branch
                # (graph encoder, projection, gates), never the LoRA weights that carry realism.
                with torch.autocast(DEV, dtype=torch.float16, enabled=(DEV == "cuda")):
                    mse_t, wbind_t, bind = train_step(unet, adapter, sched, lat.to(DT), clip.to(DT), gr, VOCAB,
                                                      variant, uncond_state=uncond, generator=gen, parts=True)
                scaler.scale(mse_t / A.accum).backward(retain_graph=wbind_t is not None)
                if wbind_t is not None:
                    gs = torch.autograd.grad(scaler.scale(wbind_t / A.accum), syn_params, allow_unused=True)
                    for p, g_ in zip(syn_params, gs):
                        if g_ is not None:
                            p.grad = g_ if p.grad is None else p.grad + g_
                mse = mse_t.detach()
            else:
                with torch.autocast(DEV, dtype=torch.float16, enabled=(DEV == "cuda")):
                    loss, mse, bind = train_step(unet, adapter, sched, lat.to(DT), clip.to(DT), gr, VOCAB, variant,
                                                 w_bind=A.w_bind, uncond_state=uncond, generator=gen)
                scaler.scale(loss / A.accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        gate = torch.tanh(torch.cat([p.detach().flatten() for p in gates.parameters()])).abs().mean().item()
        hist.append(dict(step=step + 1, mse=mse.item(), bind=None if bind is None else bind.item(), gate=gate))
        if measure_only and step == 1: t0 = time.time()                       # skip warm-up steps
        if (step + 1) % 25 == 0 or step == steps - 1:
            log(f"{variant} step {step+1}/{steps} mse={np.mean([h['mse'] for h in hist[-25:]]):.4f} "
                f"bind={hist[-1]['bind']} |tanh(gate)|={gate:.4f} {(time.time()-t0)/(step+1-start):.2f}s/step")
        if not measure_only and ((step + 1) % 100 == 0 or step == steps - 1):
            torch.save(dict(lora=get_peft_model_state_dict(unet), gates=gates.state_dict(),
                            adapter=adapter.state_dict() if adapter is not None else None,
                            opt=opt.state_dict(), scaler=scaler.state_dict(), rng=rng.getstate(),
                            gen=gen.get_state(), step=step + 1, hist=hist), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    if measure_only:
        sps = (time.time() - t0) / (n_meas - 2)
        budget = int(min(A.max_steps, A.train_minutes * 60 / sps))
        json.dump(dict(sec_per_step=sps, steps=budget, train_minutes=A.train_minutes, batch=A.batch, accum=A.accum,
                       gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"), open(budget_f, "w"), indent=1)
        log(f"measured {sps:.2f}s/step (variant {variant}) -> step budget {budget}")
        return
    final = dict(lora=get_peft_model_state_dict(unet), gates=gates.state_dict(),
                 adapter=adapter.state_dict() if adapter is not None else None, variant=variant,
                 train_sec=time.time() - t0, steps=steps,
                 n_trainable=sum(p.numel() for g in groups for p in g["params"]))
    torch.save(final, os.path.join(vdir, "final.pt"))
    json.dump(hist, open(os.path.join(vdir, "history.json"), "w"))
    log(f"{variant}: training done ({steps} steps); trainable params {final['n_trainable']}")

def stage_generate(variant):
    from peft.utils import set_peft_model_state_dict
    from PIL import Image
    tag = variant
    gdir = os.path.join(OUT, "gen_" + tag); os.makedirs(gdir, exist_ok=True)
    tok, te, unet, vae, _, lcm = load_models()
    if not DRY:   # fuse the LCM-LoRA (4-step sampling) into the base UNet for every model alike
        from diffusers import StableDiffusionPipeline
        pipe = StableDiffusionPipeline(vae=vae, text_encoder=te, tokenizer=_TOKENIZER, unet=unet, scheduler=lcm,
                                       safety_checker=None, feature_extractor=None, requires_safety_checker=False)
        pipe.load_lora_weights(LCM_ID, adapter_name="lcm"); pipe.fuse_lora(); pipe.unload_lora_weights()
        unet = pipe.unet
    te.to(DEV); unet.to(DEV, DT); vae.to(DEV, DT)
    adapter = None
    tv = variant
    no_edges = False
    if variant != "base":
        S = torch.load(os.path.join(OUT, "train_" + tv, "final.pt"), weights_only=False)
        gates = prepare_unet(unet, None, lora_config())
        set_peft_model_state_dict(unet, S["lora"]); gates.load_state_dict(S["gates"])
        unet.to(DEV, DT)
        if S["adapter"] is not None:
            adapter = new_adapter(no_pretrain=True); adapter.load_state_dict(S["adapter"]); adapter.to(DEV).eval()
    unet.eval(); unet.requires_grad_(False)
    if adapter is not None: adapter.requires_grad_(False)
    uncond = encode_text(tok, te, [""])
    jobs = [(p["prompt_id"], p["text"], p["graph"]) for p in PKG["prompts"]["fid"][:A.n_fid]]
    for p in PKG["prompts"]["swap"][:A.n_swap]:
        jobs += [(p["prompt_id"] + "_orig", p["text"], p["graph"]),
                 (p["prompt_id"] + "_swap", p["swapped_text"], p["swapped_graph"])]
    if DRY: jobs = jobs[:6]
    todo = [j for j in jobs if not os.path.exists(os.path.join(gdir, j[0] + ".png"))]
    log(f"{tag}: {len(jobs)-len(todo)} done, {len(todo)} to generate")
    bs, t0 = 8, time.time()
    for s in range(0, len(todo), bs):
        J = todo[s:s + bs]
        seeds = [int(j[0].split("_")[1]) + (0 if j[0].startswith("fid") else 50000) for j in J]  # orig & swap share seed
        clip = encode_text(tok, te, [j[1] for j in J])
        with torch.autocast(DEV, dtype=torch.float16, enabled=(DEV == "cuda")):
            ims = generate(unet, vae, lcm, clip, [j[2] for j in J], adapter, VOCAB, seeds=seeds,
                           steps=A.gen_steps, guidance=A.guidance, uncond_state=uncond, latent_hw=LAT, dtype=DT,
                           no_edges=no_edges)
        for j, im in zip(J, ims):
            Image.fromarray(im.numpy()).save(os.path.join(gdir, j[0] + ".png"))
        if s % 200 == 0:
            log(f"{tag}: {s+len(J)}/{len(todo)} images, {(time.time()-t0)/(s+len(J)):.2f}s/img")
    json.dump(dict(variant=tag, n=len(jobs), sec_per_img=(time.time() - t0) / max(len(todo), 1),
                   steps=A.gen_steps, guidance=A.guidance), open(os.path.join(gdir, "gen_info.json"), "w"))

def stage_features():
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    from PIL import Image
    fe = FeatureExtractorInceptionV3("inception-v3-compat", ["2048", "logits_unbiased"]).to(DEV).eval()
    def feats(pil_iter, n):
        P, Lg = [], []
        batch = []
        for k, im in enumerate(pil_iter):
            batch.append(torch.from_numpy(np.asarray(im.convert("RGB").resize((299, 299), Image.BICUBIC))).permute(2, 0, 1))
            if len(batch) == 64 or k == n - 1:
                with torch.no_grad():
                    p, l = fe(torch.stack(batch).to(DEV))
                P.append(p.half().cpu()); Lg.append(l.half().cpu()); batch = []
        return torch.cat(P).numpy(), torch.cat(Lg).numpy()
    f = os.path.join(OUT, "feat_real.npz")
    if not os.path.exists(f):
        n = len(PKG["paths"]) if not DRY else 8
        p, l = feats((real_image(i) for i in range(n)), n)
        np.savez_compressed(f, pool=p, logits=l); log(f"real features: {p.shape}")
    for gdir in sorted(glob.glob(os.path.join(OUT, "gen_*"))):
        v = gdir.split("gen_")[1]; f = os.path.join(OUT, f"feat_gen_{v}.npz")
        files = sorted(glob.glob(os.path.join(gdir, "*.png")))
        if os.path.exists(f) and len(np.load(f)["ids"]) == len(files):
            continue                         # up to date; recomputed if images were added
        p, l = feats((Image.open(x) for x in files), len(files))
        np.savez_compressed(f, pool=p, logits=l, ids=np.array([os.path.basename(x)[:-4] for x in files]))
        log(f"features {v}: {p.shape}")

def stage_pack():
    from PIL import Image
    z = os.path.join(OUT, "syngraph_results_upload.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as Z:
        for pat in ["log_*.txt", "step_budget.json", "feat_*.npz", "train_*/history.json", "gen_*/gen_info.json"]:
            for f in glob.glob(os.path.join(OUT, pat)): Z.write(f, os.path.relpath(f, OUT))
        for f in glob.glob(os.path.join(OUT, "train_*", "final.pt")):
            S = torch.load(f, weights_only=False)
            small = {k: S[k] for k in ("lora", "gates", "adapter", "variant", "train_sec", "steps", "n_trainable")}
            tmp = f + ".small"; torch.save(small, tmp); Z.write(tmp, os.path.relpath(f, OUT)); os.remove(tmp)
        for f in glob.glob(os.path.join(OUT, "gen_*", "*.png")):
            im = Image.open(f).convert("RGB").resize((256, 256), Image.BICUBIC)
            tmp = "/tmp/_x.jpg"; im.save(tmp, quality=92)
            Z.write(tmp, os.path.relpath(f, OUT)[:-4] + ".jpg")
    log(f"packed {z} ({os.path.getsize(z)/1e6:.1f} MB)")

if __name__ == "__main__":
    log(f"=== stage {A.stage} {A.variant or ''} device={DEV} dry={DRY}")
    {"prep": stage_prep, "time": lambda: stage_train(A.variant or "syngraph", measure_only=True),
     "train": lambda: stage_train(A.variant), "generate": lambda: stage_generate(A.variant),
     "features": stage_features, "pack": stage_pack}[A.stage]()
