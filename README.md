# SynGraph: Injecting Dependency-Graph Syntax into Text-to-Image Diffusion for Improved Realism

Code, results and figures for the paper by **Yogesh Kakde, Sandeep Kumar Dash** (National Institute of Technology (NIT), Mizoram) and **Ranjita Das** (National Institute of Technology (NIT) Agartala).

SynGraph parses each prompt into a typed dependency graph, encodes it with a relational graph-attention network, and injects one syntax token per noun (plus a global token) into every cross-attention layer of Stable Diffusion 1.5 through a zero-initialised gate that reuses the layer's own key and value projections. Only **3.96M parameters (0.46% of the UNet)** are trained, in about 30 minutes on one NVIDIA T4.

| Paper name | Code name | What it is |
|---|---|---|
| SD 1.5 | `base` | Stable Diffusion 1.5, no adaptation |
| LoRA baseline | `lora` | LoRA rank 8, no syntax |
| SynGraph-I | `syngraph` | syntax tokens + binding loss on all trainable weights, every timestep |
| SynGraph-II w/o L_bind | `abl_no_bind` | ablation: syntax tokens, no binding loss |
| **SynGraph-II** | `syngraph_v2` | binding gradient routed only into the syntax branch, t < 600, whole-object nouns excluded |

## Results (CUB-200-2011, 1,000 test prompts)

| Model | FID ↓ | KID×1000 ↓ | IS ↑ | Precision ↑ | Recall ↑ | Swap (%) ↑ |
|---|---|---|---|---|---|---|
| SD 1.5 | 37.51 | 18.18 | 2.94 | 0.593 | 0.265 | 14.2 |
| LoRA baseline | 34.68 | 14.99 | 2.89 | 0.650 | 0.270 | 10.7 |
| SynGraph-I | 40.56 | 21.60 | 2.85 | 0.260 | 0.252 | 13.1* |
| SynGraph-II w/o L_bind | 33.68 | 14.31 | 2.97 | 0.656 | 0.259 | 12.7 |
| **SynGraph-II** | **30.71** | **11.76** | **3.12** | 0.506 | **0.323** | 11.2 |

\*199 swap pairs; all other models 599. Paired bootstrap: SynGraph-II vs. LoRA −3.46 FID (95% CI [−4.54, −2.37]), vs. SD 1.5 −6.48, vs. the ablation −2.50. Attribute binding (swap test) is not improved by any model; see the paper's limitations. All numbers are in [`results/diffusion/eval_metrics.json`](results/diffusion/eval_metrics.json) and [`results/diffusion/fid_robustness.json`](results/diffusion/fid_robustness.json).

![Gallery](figures/fig_gallery.jpg)

## Interactive demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ykakde/SynGraph/blob/main/app/SynGraph_Demo.ipynb)

Try SynGraph-II in the browser: open the notebook in Colab, choose a **T4 GPU** and run all cells. It downloads the trained weights from the Release and prints a public `gradio.live` link. The interface generates images from your own caption or a CUB caption, shows the syntax graph the model receives, compares SD 1.5, LoRA and SynGraph-II with the same seed, and runs a live colour-swap test. Details in [`app/README.md`](app/README.md).

### Demo video

[![Watch the demo on YouTube](https://img.shields.io/badge/%E2%96%B6%20Watch%20the%20demo-YouTube%20%C2%B7%209%20min-red?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/_hhOn1tkLbs)

A narrated walkthrough of the interface: generating images, the syntax graph, comparing models and the colour-swap test. **Click the picture to play the video.**

<a href="https://youtu.be/_hhOn1tkLbs"><img src="figures/demo_video_thumbnail.jpg" alt="Play the SynGraph-II demo video" width="720"></a>

## Repository structure

```
syngraph/            model package
  parse.py             caption -> typed dependency graph, (modifier, noun) pairs, CLIP token alignment
  encoder.py           relational graph-attention encoder (+ BiLSTM / bag-of-words baselines)
  diffusion.py         syntax adapter, gated decoupled cross-attention, binding loss
  train_core.py        training step and model variants
  sampling.py          deterministic 4-step sampling with paired seeds
app/
  app.py               Gradio demo (Generate, syntax graph, compare, swap colours, download)
  SynGraph_Demo.ipynb  one-click Colab notebook with a public link
colab/
  colab_run.py         GPU pipeline: prep, train, generate, features, pack
  SynGraph_Colab.ipynb notebook that runs the pipeline on a Colab T4
scripts/             CPU scripts (Phase 1, data package, evaluation, figures)
results/
  phase1/              feature-extraction results (Tables II-III, Fig. 3, corpus statistics)
  diffusion/           metrics, paired tests, robustness, training histories, generation timings, logs
figures/             figures of the paper
data/README.md       how to obtain the dataset and captions
```

| Paper item | Produced by | Result file |
|---|---|---|
| Section IV-A statistics, Fig. 3 | `scripts/corpus_stats.py`, `scripts/make_figures_extra.py` | `results/phase1/corpus_stats.json` |
| Table II | `scripts/obj1_experiment.py`, `obj1_analysis.py`, `obj1_challenge.py`, `challenge_analysis.py` | `results/phase1/obj1_summary.json`, `challenge_summary.json` |
| Table III | `scripts/obj1_challenge.py`, `challenge_analysis.py` | `results/phase1/challenge_summary.json` |
| Parse-error analysis | `scripts/challenge_unfiltered_eval.py` | `results/phase1/challenge_unfiltered.json` |
| Tables IV, VI, VII | `colab/colab_run.py` (GPU), then `scripts/eval_generated.py` | `results/diffusion/eval_metrics.json` |
| Table V | `scripts/fid_robustness.py` | `results/diffusion/fid_robustness.json` |
| Figs. 2, 4, 5 | `scripts/make_figures.py` | `figures/` |
| Fig. 6 | `scripts/make_figures_extra.py` | `figures/` |
| Parameter counts | `scripts/dryrun.py` | `results/diffusion/param_counts.json` |

## Installation

```bash
git clone https://github.com/ykakde/SynGraph.git && cd SynGraph
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The GPU stages were run on Google Colab (NVIDIA T4, 16 GB) with the package versions pinned in the notebook; everything else runs on a CPU.

## Reproducing the paper

**Data.** See [`data/README.md`](data/README.md): CUB-200-2011 and the captions of Reed et al. (2016). The images are not redistributed here.

**1. Syntactic feature extraction (CPU, about 5 h on 2 cores).**
```bash
bash scripts/run_phase1.sh /path/to/CUB_200_2011 /path/to/text_c10
```
Builds the metadata, parses all 117,880 captions, runs the encoder comparison (5 encoders × 3 seeds) and the challenge set, and writes `data/prompt_sets.pkl` and `data/package.pkl`. To skip this step, download `syngraph_data.zip` from the Release (it contains `data/package.pkl`).

**2. Training and generation (GPU).** Open [`colab/SynGraph_Colab.ipynb`](colab/SynGraph_Colab.ipynb) in Colab, put the CUB archive and `syngraph_data.zip` in `MyDrive/syngraph`, and run the cells in order. Training takes about 25–30 min per model and generation about 40 min per model on a T4. To skip training, unzip `syngraph_checkpoints.zip` from the Release into the notebook's output folder (`unzip syngraph_checkpoints.zip -d $SG_OUT`); the training cells then detect the existing `final.pt` files and go straight to generation. A CPU test of the whole pipeline on tiny random networks: `python colab/colab_run.py STAGE VARIANT --dry`.

**3. Evaluation and figures (CPU).** With the folder of generated images and features (`RUN_DIR`, the notebook's output folder):
```bash
python scripts/eval_generated.py RUN_DIR        # Tables IV, VI, VII -> RUN_DIR/eval_metrics.json
python scripts/fid_robustness.py RUN_DIR        # Table V
python scripts/make_figures.py RUN_DIR          # Figs. 2, 4, 5
python scripts/make_figures_extra.py            # Figs. 3, 6
```
To evaluate without a GPU, download `syngraph_features.zip` from the Release and run `unzip syngraph_features.zip -d run`, then the commands above with `RUN_DIR=run`. Figs. 2 and 5 also need the generated images; Fig. 4 uses the training histories in `results/diffusion/training/`.

## Release assets

| File | Contents |
|---|---|
| `syngraph_data.zip` | `data/package.pkl`: vocabulary, pretrained graph encoder, training captions and graphs, evaluation prompts |
| `syngraph_checkpoints.zip` | trained weights `train_{lora,syngraph,abl_no_bind,syngraph_v2}/final.pt` (LoRA, gates, syntax adapter) |
| `syngraph_features.zip` | Inception features of the real test images and of all generated sets, generation timings |
| `syngraph_phase1_models.zip` | the 15 caption-to-attribute encoders of Table II and the pretrained graph encoder |

## License

Code: MIT (see [`LICENSE`](LICENSE)). Stable Diffusion 1.5 weights are under the CreativeML OpenRAIL-M license, LCM-LoRA under its own license, and the CUB-200-2011 images and captions under the terms of their authors; none of these are included in this repository.

## Citation

The paper is under submission; citation details will be added after publication.
