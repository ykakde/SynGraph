"""Build data/cub_meta.npz from the CUB-200-2011 metadata files.

Usage: python scripts/build_cub_meta.py /path/to/CUB_200_2011

Stores, for the 11,788 images in images.txt order:
  paths      relative image paths
  cls        class id (1..200)
  split      1 = training image, 0 = test image (train_test_split.txt)
  Y          312 binary attribute labels (is_present)
  C          annotator certainty (1..4) for each label
  attr_names the 312 attribute names
A few lines of image_attribute_labels.txt carry an extra field; only the first
four fields (image, attribute, is_present, certainty) are used.
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_pairs(path):
    return [line.split() for line in open(path) if line.strip()]


def main(cub):
    images = read_pairs(os.path.join(cub, "images.txt"))
    ids = [int(a) for a, _ in images]
    paths = np.array([p for _, p in images], dtype=object)
    pos = {i: k for k, i in enumerate(ids)}
    split = np.zeros(len(ids), dtype=np.int64)
    for a, b in read_pairs(os.path.join(cub, "train_test_split.txt")):
        split[pos[int(a)]] = int(b)
    cls = np.zeros(len(ids), dtype=np.int64)
    for a, b in read_pairs(os.path.join(cub, "image_class_labels.txt")):
        cls[pos[int(a)]] = int(b)
    names_file = os.path.join(cub, "attributes.txt")
    if not os.path.exists(names_file):
        names_file = os.path.join(os.path.dirname(cub.rstrip("/")), "attributes.txt")
    attr_names = np.array([line.split(maxsplit=1)[1].strip() for line in open(names_file) if line.strip()])
    Y = np.zeros((len(ids), len(attr_names)), dtype=np.int8)
    C = np.zeros((len(ids), len(attr_names)), dtype=np.int8)
    for line in open(os.path.join(cub, "attributes", "image_attribute_labels.txt")):
        f = line.split()
        if len(f) < 4:
            continue
        i, a, present, cert = int(f[0]), int(f[1]), int(f[2]), int(f[3])
        Y[pos[i], a - 1] = present
        C[pos[i], a - 1] = cert
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    out = os.path.join(ROOT, "data", "cub_meta.npz")
    np.savez(out, Y=Y, C=C, split=split, cls=cls, paths=paths, attr_names=attr_names)
    print(f"{out}: {len(ids)} images, {int(split.sum())} train / {int((split == 0).sum())} test, "
          f"{len(attr_names)} attributes")


if __name__ == "__main__":
    main(sys.argv[1])
