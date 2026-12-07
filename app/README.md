# SynGraph-II interactive demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ykakde/SynGraph/blob/main/app/SynGraph_Demo.ipynb)

A web interface (Gradio) for the trained SynGraph-II model. Type a caption, or pick one from the CUB-200-2011 test set, and use the buttons:

| Button | What it does |
|---|---|
| **Generate** | 1–4 images from SynGraph-II (seeds `seed`, `seed+1`, …) |
| **Show syntax graph** | the spaCy dependency parse, the (modifier → noun) binding pairs and the syntax tokens the model receives |
| **Compare models** | SD 1.5, LoRA baseline and SynGraph-II with the same caption and seed |
| **Swap colours** | exchanges the first two different colour words and generates both captions with the same seed (live swap test) |
| **Download** | the last image (PNG) or images (ZIP) |
| **Random CUB caption** | a random caption from the 1,000 test prompts of the paper |
| **Clear** | resets the page |

Settings: seed (same seed = same image), number of images, guidance scale (1.5 in the paper). Sampling uses LCM-LoRA with 4 steps, exactly as in the paper.

## Run on Google Colab (public link)

1. Click the **Open in Colab** badge above.
2. Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all.
3. Open the `https://….gradio.live` link printed by the last cell.

The notebook downloads the code, `syngraph_data.zip` and `syngraph_checkpoints.zip` from the [v1.0 Release](https://github.com/ykakde/SynGraph/releases/tag/v1.0); no Google Drive is needed. The first start takes about 5 minutes; each image then takes about 1 s on a T4. The public link works while the notebook runs, for at most 72 hours.

## Run elsewhere

```bash
pip install -r requirements.txt gradio
python -m spacy download en_core_web_sm
# data/package.pkl from syngraph_data.zip (unzip in the repository root)
# weights: unzip syngraph_checkpoints.zip into a folder, e.g. weights/
python app/app.py --weights weights            # local: http://127.0.0.1:7860
python app/app.py --weights weights --share    # also a public gradio.live link
python app/app.py --dry                        # tiny random networks on CPU, tests the interface only
```

Without a GPU, generation works but takes about a minute per image.

**Note.** SynGraph-II gives the most realistic images in the paper (FID 30.71 on CUB-200-2011), but colours are not always placed on the right part; the Swap colours button shows this limitation. The model was fine-tuned on bird captions only.
