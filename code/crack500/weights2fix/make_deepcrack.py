"""Write image/mask lists and configs/data_deepcrack.yaml for the DeepCrack dataset (Liu et al., 2019).

  python -m weights2fix.make_deepcrack data/DeepCrack
Finds the train/test image and label folders under the given folder, pairs files by name, and writes
train.txt (adaptation images; also used for BN re-estimation), val.txt (= the same labelled adaptation images, which
the agent splits into a search half and a hidden check half) and test.txt (the official test split, scored once).
"""
import os
import sys

root = os.path.abspath(sys.argv[1])
IMG = (".jpg", ".jpeg", ".png", ".bmp")
dirs = {}
for d, _, files in os.walk(root):
    if any(f.lower().endswith(IMG) for f in files):
        dirs[os.path.relpath(d, root)] = sorted(f for f in files if f.lower().endswith(IMG))


def find(split, kind):
    keys = {"img": ("img", "image"), "lab": ("lab", "label", "gt", "mask")}[kind]
    c = [d for d in dirs if split in d.lower() and any(k in os.path.basename(d).lower() for k in keys)]
    if len(c) != 1:
        sys.exit(f"cannot find the {split} {kind} folder (candidates: {c}); folders found: {sorted(dirs)}")
    return c[0]


lists = {}
for split in ("train", "test"):
    di, dl = find(split, "img"), find(split, "lab")
    labs = {os.path.splitext(f)[0]: f for f in dirs[dl]}
    pairs = [(os.path.join(di, f), os.path.join(dl, labs[os.path.splitext(f)[0]]))
             for f in dirs[di] if os.path.splitext(f)[0] in labs]
    if not pairs:
        sys.exit(f"no image/label pairs matched by name in {di} and {dl}")
    lists[split] = pairs
    print(f"{split}: {len(pairs)} pairs ({di} + {dl})")
for name, split in (("train.txt", "train"), ("val.txt", "train"), ("test.txt", "test")):
    with open(os.path.join(root, name), "w") as f:
        f.writelines(f"{a} {b}\n" for a, b in lists[split])
cfg = "configs/data_deepcrack.yaml"
with open(cfg, "w") as f:
    f.write(f"dataset: deepcrack\ndata_root: {root}\ntrain_list: train.txt\nval_list: val.txt\ntest_list: test.txt\n")
print(f"wrote {root}/train.txt, val.txt, test.txt and {cfg}")
