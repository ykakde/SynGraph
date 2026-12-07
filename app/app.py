"""SynGraph-II interactive demo (Gradio).

Type a caption (or pick one from CUB-200-2011) and generate images with
SynGraph-II, inspect the dependency graph and syntax tokens, compare against
Stable Diffusion 1.5 and the LoRA baseline, and run a live colour-swap test.

Usage (Google Colab, one NVIDIA T4; see app/SynGraph_Demo.ipynb):
    python app/app.py --weights /content/weights --share
--weights  folder that contains train_lora/final.pt and train_syngraph_v2/final.pt
           (unzip syngraph_checkpoints.zip from the GitHub Release there)
--share    print a public gradio.live link (valid while the session runs, max. 72 h)
--dry      tiny random networks on CPU: tests the interface without a GPU or weights
"""
import os, sys, re, time, random, pickle, argparse, threading, tempfile, zipfile, html
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from syngraph.parse import normalise, caption_to_graph, EDGE_TYPES
from syngraph.encoder import SyntaxGraphEncoder
from syngraph.diffusion import SyntaxAdapter, prepare_unet
from syngraph.sampling import generate

SD_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LCM_ID = "latent-consistency/lcm-lora-sdv1-5"
COLOURS = ["blue", "brown", "iridescent", "purple", "rufous", "grey", "gray", "yellow", "olive", "green",
           "pink", "orange", "black", "white", "red", "buff"]
MODEL_NAMES = {"base": "SD 1.5", "lora": "LoRA baseline", "syngraph_v2": "SynGraph-II"}
EXAMPLES = [
    "a small fluffy bird with a long black beak and short thighs, blue head and tailbars with a white breast.",
    "this brightly colored bird has a yellow breast, belly and crown with a long pointed black beak.",
    "this bird has a white belly, grey wing and head.",
    "this bird has a black crown as well as a yellow belly",
    "this bird has a black breast and belly with a red crown.",
    "a black bird with a white breast, it has bright orange legs and a very long red beak.",
]


# ------------------------------------------------------------------ model wrapper
class SynGraphDemo:
    def __init__(self, weights, package, dry=False):
        self.dry = dry
        self.dev = "cuda" if torch.cuda.is_available() and not dry else "cpu"
        self.dt = torch.float16 if self.dev == "cuda" else torch.float32
        self.lat = 8 if dry else 64
        self.lock = threading.Lock()
        pkg = pickle.load(open(package, "rb"))
        self.vocab = pkg["vocab"]
        self.cub_captions = [p["text"] for p in pkg["prompts"]["fid"]]
        import spacy
        self.nlp = spacy.load("en_core_web_sm")
        self._load(weights)

    def _load(self, weights):
        from transformers import CLIPTextModel
        from diffusers import UNet2DConditionModel, AutoencoderKL, LCMScheduler
        from peft import LoraConfig
        from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
        self._set_lora = set_peft_model_state_dict
        cfg = dict(num_train_timesteps=1000, beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012)
        if self.dry:
            from transformers import CLIPTextConfig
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
            unet = UNet2DConditionModel(sample_size=self.lat, in_channels=4, out_channels=4, layers_per_block=1,
                                        down_block_types=("CrossAttnDownBlock2D",) * 3 + ("DownBlock2D",),
                                        up_block_types=("UpBlock2D",) + ("CrossAttnUpBlock2D",) * 3,
                                        block_out_channels=(32, 64, 64, 64), cross_attention_dim=768, attention_head_dim=8)
            vae = AutoencoderKL(block_out_channels=(32, 32, 32, 32), down_block_types=("DownEncoderBlock2D",) * 4,
                                up_block_types=("UpDecoderBlock2D",) * 4, latent_channels=4, norm_num_groups=32)
            sched = LCMScheduler(**cfg)
        else:
            from transformers import CLIPTokenizer
            from diffusers import StableDiffusionPipeline
            T = CLIPTokenizer.from_pretrained(SD_ID, subfolder="tokenizer")
            tok = lambda texts: T(texts, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
            te = CLIPTextModel.from_pretrained(SD_ID, subfolder="text_encoder", torch_dtype=self.dt)
            unet = UNet2DConditionModel.from_pretrained(SD_ID, subfolder="unet", torch_dtype=self.dt)
            vae = AutoencoderKL.from_pretrained(SD_ID, subfolder="vae", torch_dtype=self.dt)
            sched = LCMScheduler.from_pretrained(SD_ID, subfolder="scheduler")
            # fuse the LCM-LoRA (4-step sampling) into the base UNet, exactly as in the paper
            pipe = StableDiffusionPipeline(vae=vae, text_encoder=te, tokenizer=T, unet=unet, scheduler=sched,
                                           safety_checker=None, feature_extractor=None, requires_safety_checker=False)
            pipe.load_lora_weights(LCM_ID, adapter_name="lcm"); pipe.fuse_lora(); pipe.unload_lora_weights()
            unet = pipe.unet
        lcfg = LoraConfig(r=8, lora_alpha=8, init_lora_weights="gaussian", target_modules=["to_q", "to_k", "to_v", "to_out.0"])
        self.gates = prepare_unet(unet, None, lcfg)
        self.tok, self.te, self.unet, self.vae, self.sched = tok, te.to(self.dev), unet.to(self.dev, self.dt), vae.to(self.dev, self.dt), sched
        self.unet.eval(); self.unet.requires_grad_(False)
        self.uncond = self._encode([""])
        # trained weights of the LoRA baseline and SynGraph-II; SD 1.5 = zero LoRA and closed gates
        self.states = {}
        for v in ("lora", "syngraph_v2"):
            f = os.path.join(weights or "", "train_" + v, "final.pt")
            if os.path.exists(f):
                self.states[v] = torch.load(f, map_location="cpu", weights_only=False)
            elif self.dry:
                self.states[v] = dict(lora=get_peft_model_state_dict(self.unet), gates=self.gates.state_dict(),
                                      adapter=SyntaxAdapter(SyntaxGraphEncoder(len(self.vocab))).state_dict() if v == "syngraph_v2" else None)
            else:
                raise FileNotFoundError(f"missing {f}: unzip syngraph_checkpoints.zip from the GitHub Release into --weights")
        ref = self.states["lora"]
        self.states["base"] = dict(lora={k: torch.zeros_like(t) for k, t in ref["lora"].items()},
                                   gates={k: torch.zeros_like(t) for k, t in ref["gates"].items()}, adapter=None)
        self.adapter = SyntaxAdapter(SyntaxGraphEncoder(len(self.vocab)))
        self.adapter.load_state_dict(self.states["syngraph_v2"]["adapter"])
        self.adapter.to(self.dev).eval().requires_grad_(False)
        self.gate_mean = float(torch.tanh(torch.cat([t.flatten().float() for t in self.states["syngraph_v2"]["gates"].values()])).abs().mean())
        self.current = None

    @torch.no_grad()
    def _encode(self, texts):
        return self.te(self.tok(texts).to(self.dev))[0].to(self.dt)

    def _use(self, variant):
        if self.current == variant:
            return
        S = self.states[variant]
        self._set_lora(self.unet, S["lora"])
        self.gates.load_state_dict(S["gates"])
        self.current = variant

    def graph(self, text):
        t = normalise(text)
        doc = self.nlp(t)
        return t, doc, caption_to_graph(doc, t)

    @torch.no_grad()
    def images(self, text, variant, seeds, guidance=1.5, steps=4):
        t, _, g = self.graph(text)
        with self.lock:
            self._use(variant)
            clip = self._encode([t] * len(seeds))
            adapter = self.adapter if variant == "syngraph_v2" else None
            with torch.autocast(self.dev, dtype=torch.float16, enabled=(self.dev == "cuda")):
                ims = generate(self.unet, self.vae, self.sched, clip, [g] * len(seeds), adapter, self.vocab,
                               seeds=seeds, steps=steps, guidance=guidance, uncond_state=self.uncond,
                               latent_hw=self.lat, dtype=self.dt)
        from PIL import Image
        return [Image.fromarray(x.numpy()) for x in ims]


# ------------------------------------------------------------------ helpers
def swap_colours(text):
    """Exchange the first two different colour words of a caption; None if there are fewer than two."""
    found = [(m.start(), m.end(), m.group(1)) for m in re.finditer(r"\b(" + "|".join(COLOURS) + r")\b", text, flags=re.I)]
    if not found:
        return None
    a = found[0]
    b = next((x for x in found[1:] if x[2].lower() != a[2].lower()), None)
    if b is None:
        return None
    return text[:a[0]] + b[2] + text[a[1]:b[0]] + a[2] + text[b[1]:]


def save_for_download(items, tag):
    d = tempfile.mkdtemp(prefix="syngraph_")
    paths = []
    for k, (im, cap) in enumerate(items):
        name = re.sub(r"[^a-z0-9]+", "_", cap.lower()).strip("_")[:60] or f"image_{k}"
        p = os.path.join(d, f"{k + 1:02d}_{name}.png"); im.save(p); paths.append(p)
    if len(paths) == 1:
        return paths[0]
    z = os.path.join(d, f"syngraph_{tag}.zip")
    with zipfile.ZipFile(z, "w") as Z:
        for p in paths: Z.write(p, os.path.basename(p))
    return z


def graph_picture(doc, g):
    """Dependency arcs drawn with matplotlib (shown as an image, works in every Gradio version).
    Orange arcs: (modifier, noun) binding pairs used by SynGraph."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    toks = [t for t in doc if t.pos_ not in ("PUNCT", "SPACE")]
    pos = {t.i: k for k, t in enumerate(toks)}
    kept = [t for t in doc if t.pos_ not in ("PUNCT", "DET", "SPACE", "SYM")]
    pair_ids = {(kept[m].i, kept[h].i) for m, h in g["pairs"]}
    arcs = [(pos[t.head.i], pos[t.i], t.dep_, (t.i, t.head.i) in pair_ids)
            for t in toks if t.head.i != t.i and t.head.i in pos]
    n, base = len(toks), 0.45
    hmax = max([0.35 + 0.3 * abs(x2 - x1) for x1, x2, _, _ in arcs] + [0.6])
    fig, ax = plt.subplots(figsize=(max(6, 1.05 * n), 1.3 + 0.75 * hmax), dpi=130)
    for x1, x2, dep, hot in sorted(arcs, key=lambda a: -abs(a[1] - a[0])):
        H = 0.35 + 0.3 * abs(x2 - x1)
        col, lw = ("#D9822B", 2.4) if hot else ("#7A8594", 1.2)
        u = np.linspace(0, 1, 60)
        xs, ys = x1 + (x2 - x1) * u, base + H * np.sin(np.pi * u)
        ax.plot(xs, ys, color=col, lw=lw, solid_capstyle="round")
        ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-4], ys[-4]),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, mutation_scale=12))
        ax.text((x1 + x2) / 2, base + H, dep, ha="center", va="center", fontsize=9, color=col,
                fontweight="bold" if hot else "normal", bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    for t in toks:
        k = pos[t.i]
        ax.text(k, 0.3, t.text, ha="center", va="top", fontsize=12, color="#111111")
        ax.text(k, -0.08, t.pos_, ha="center", va="top", fontsize=8.5, color="#8A93A8")
    ax.set_xlim(-0.7, n - 0.3); ax.set_ylim(-0.35, base + hmax + 0.25); ax.axis("off")
    fig.tight_layout(pad=0.3)
    buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor="white"); plt.close(fig)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def graph_html(demo, text):
    t, doc, g = demo.graph(text)
    w = g["words"]
    pairs = ", ".join(f"<b>{html.escape(w[m])}</b> &rarr; <b>{html.escape(w[h])}</b>" for m, h in g["pairs"]) or "none found"
    nouns = [w[i] for i in g["nouns"]][:8]
    toks = ["global"] + nouns
    rel = [e for e in g["edge_type"] if e < len(EDGE_TYPES)]
    info = (f"<p><b>Graph:</b> {len(w)} nodes, {len(rel)} typed dependency edges (11 relation types, both directions + self-loop = 23). "
            f"Orange arcs in the picture are the binding pairs.</p>"
            f"<p><b>Binding pairs (modifier &rarr; noun):</b> {pairs}</p>"
            f"<p><b>Syntax tokens sent to SynGraph-II ({len(toks)}):</b> {', '.join(html.escape(x) for x in toks)} "
            f"&mdash; each projected to 768 numbers.</p>"
            f"<p style='opacity:0.7'>Average gate opening of the loaded SynGraph-II: {demo.gate_mean:.2f}. "
            f"Parser errors pass into the tokens (e.g. a noun tagged as a verb is not a token).</p>")
    return graph_picture(doc, g), info


# ------------------------------------------------------------------ interface
def build_ui(demo):
    import gradio as gr

    def need(text):
        if not text or not text.strip():
            raise gr.Error("Enter a caption first, or pick an example.")
        return text.strip()

    def seeds_from(seed, n):
        s = int(seed) if seed is not None else 0
        return [s + k for k in range(int(n))]

    def do_generate(text, seed, n):
        text = need(text); t0 = time.time()
        ss = seeds_from(seed, n)
        ims = demo.images(text, "syngraph_v2", ss)
        items = [(im, f"SynGraph-II, seed {s}") for im, s in zip(ims, ss)]
        return items, f"Generated {len(ims)} image(s) with SynGraph-II in {time.time() - t0:.1f} s.", save_for_download(items, "generate")

    def do_compare(text, seed):
        text = need(text); t0 = time.time(); s = int(seed or 0)
        items = []
        for v in ("base", "lora", "syngraph_v2"):
            items.append((demo.images(text, v, [s])[0], f"{MODEL_NAMES[v]}, seed {s}"))
        return items, f"Same caption and seed for all three models ({time.time() - t0:.1f} s).", save_for_download(items, "compare")

    def do_swap(text, seed):
        text = need(text); sw = swap_colours(text)
        if sw is None:
            raise gr.Error("The swap test needs two different colour words in the caption (e.g. 'black breast ... red crown').")
        t0 = time.time(); s = int(seed or 0)
        a = demo.images(text, "syngraph_v2", [s])[0]
        b = demo.images(sw, "syngraph_v2", [s])[0]
        items = [(a, "Original: " + text), (b, "Swapped: " + sw)]
        msg = (f"Swapped caption: \"{sw}\" ({time.time() - t0:.1f} s). Same seed for both. "
               "If the colours move with the words, the binding is followed; the paper reports that this "
               "often fails (prior-induced leakage).")
        return items, msg, save_for_download(items, "swap")

    def do_graph(text):
        return graph_html(demo, need(text))

    def do_random():
        return random.choice(demo.cub_captions)

    def do_clear():
        return "", [], "", None, "", None

    intro = ("# SynGraph-II: dependency-graph syntax in Stable Diffusion\n"
             "Type a bird description or pick one, then press a button. "
             "**Generate**: SynGraph-II images. **Show syntax graph**: how the caption is parsed and which syntax tokens the model receives. "
             "**Compare**: SD 1.5, LoRA baseline and SynGraph-II with the same seed. "
             "**Swap colours**: exchanges two colour words and generates both captions (live swap test). "
             "**Download**: saves the last images.\n\n"
             "SynGraph-II gives the most realistic images in the paper (FID 30.71 on CUB-200-2011), "
             "but colours are not always placed on the right part; the model was fine-tuned on birds only. "
             "Code and weights: [github.com/ykakde/SynGraph](https://github.com/ykakde/SynGraph)")

    with gr.Blocks(title="SynGraph-II demo") as ui:
        gr.Markdown(intro)
        with gr.Row():
            with gr.Column(scale=5):
                text = gr.Textbox(label="Caption", lines=3, placeholder="e.g. this bird has a black breast and belly with a red crown.")
                gr.Examples(EXAMPLES, inputs=text, label="Example captions (CUB-200-2011 test set)")
                with gr.Row():
                    b_rand = gr.Button("Random CUB caption", size="sm")
                    b_clear = gr.Button("Clear", size="sm")
                with gr.Row():
                    seed = gr.Number(label="Seed (same seed = same image)", value=0, precision=0)
                    n = gr.Slider(1, 4, value=1, step=1, label="Images (Generate only)")
                with gr.Row():
                    b_gen = gr.Button("Generate", variant="primary")
                    b_graph = gr.Button("Show syntax graph")
                with gr.Row():
                    b_cmp = gr.Button("Compare models")
                    b_swap = gr.Button("Swap colours")
                b_dl = gr.DownloadButton("Download", value=None)
                info = gr.Markdown()
            with gr.Column(scale=4):
                gallery = gr.Gallery(label="Images", columns=2, height=560, object_fit="contain", preview=False)
        graph_img = gr.Image(label="Dependency graph (spaCy)", type="pil", interactive=False)
        graph = gr.HTML()

        b_gen.click(do_generate, [text, seed, n], [gallery, info, b_dl])
        b_cmp.click(do_compare, [text, seed], [gallery, info, b_dl])
        b_swap.click(do_swap, [text, seed], [gallery, info, b_dl])
        b_graph.click(do_graph, [text], [graph_img, graph])
        b_rand.click(do_random, [], [text])
        b_clear.click(do_clear, [], [text, gallery, info, graph_img, graph, b_dl])
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.environ.get("SG_WEIGHTS", "/content/weights"))
    ap.add_argument("--package", default=os.path.join(ROOT, "data", "package.pkl"))
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    A = ap.parse_args()
    print("loading models ...", flush=True)
    demo = SynGraphDemo(A.weights, A.package, dry=A.dry)
    print(f"ready on {demo.dev}", flush=True)
    build_ui(demo).queue(default_concurrency_limit=1).launch(share=A.share, server_port=A.port)


if __name__ == "__main__":
    main()
