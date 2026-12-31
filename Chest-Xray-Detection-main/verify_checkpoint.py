"""Check a checkpoint file: exists, size, sha256, loadability, classes.

    python verify_checkpoint.py [models/efficientnet_b0_best.pth]
"""
import argparse
import hashlib
import os
import sys

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("path", nargs="?", default="models/efficientnet_b0_best.pth")
args = parser.parse_args()

if not os.path.isfile(args.path):
    print(f"MISSING: {args.path}")
    sys.exit(1)

size = os.path.getsize(args.path)
print(f"File exists : True")
print(f"File size   : {size} bytes ({size / 1e6:.2f} MB)")

h = hashlib.sha256()
with open(args.path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
print(f"SHA-256     : {h.hexdigest()}")

checkpoint = torch.load(args.path, map_location="cpu", weights_only=True)
print("Keys        :", list(checkpoint))
print("Classes     :", checkpoint.get("class_names"))
print("Image size  :", checkpoint.get("image_size"))
print("Frozen      :", checkpoint.get("frozen_features"))
missing = {"model_state_dict", "class_names", "class_to_idx", "image_size", "mean", "std"} - set(checkpoint)
if missing:
    print("ERROR: missing keys:", sorted(missing))
    sys.exit(2)
print("Checkpoint OK")
