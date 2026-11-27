# Data

The dataset is not redistributed here. You need:

1. **CUB-200-2011** (Wah et al., 2011): images, bounding boxes, train/test split, class labels and the 312 binary attributes with annotator certainties.
   Download from the dataset page: https://www.vision.caltech.edu/datasets/cub_200_2011/
   The folder should contain `images/`, `images.txt`, `bounding_boxes.txt`, `train_test_split.txt`, `image_class_labels.txt` and `attributes/image_attribute_labels.txt`; `attributes.txt` may sit in the same folder or one level above.

2. **Captions of Reed et al. (2016)**: ten captions per image, folder `text_c10/` (one `.txt` file per image, in the same class sub-folders as the images). They are available from the authors' project page: https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/zero-shot-learning/learning-deep-representations-of-fine-grained-visual-descriptions

Files created in this folder by the scripts (not tracked by git):

| File | Created by | Contents |
|---|---|---|
| `cub_meta.npz` | `scripts/build_cub_meta.py` | image paths, classes, split, attribute labels and certainties |
| `cub_graphs.pkl` | `scripts/parse_corpus.py` | typed dependency graphs of all 117,880 captions |
| `swap_set.pkl` | `scripts/build_swap_set.py` | 1,893 annotation-verified colour-swap items |
| `challenge_set.pkl`, `challenge_unfiltered.pkl` | `scripts/build_challenge.py` | syntactic challenge set (10,394 test items) |
| `prompt_sets.pkl` | `scripts/build_prompt_sets.py` | 1,000 FID prompts and 600 swap pairs |
| `package.pkl` | `scripts/build_package.py` | everything the GPU pipeline needs (also in the Release as `syngraph_data.zip`) |
