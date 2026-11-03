"""Pack the competition PNGs into one uint8 .npz so training never touches 52k small files.

Usage: python src/pack_data.py [data_dir] [out_path]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

data = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "data/cifar_pack.npz")

train = pd.read_csv(data / "train_labels.csv").sort_values("id")
test = pd.read_csv(data / "test.csv").sort_values("id")


def load(folder, names):
    return np.stack([np.asarray(Image.open(data / folder / n).convert("RGB")) for n in names])


x_train = load("train_images", train.filename)
x_test = load("test_images", test.filename)
np.savez_compressed(out, x_train=x_train, y_train=train.label.to_numpy(np.int64),
                    x_test=x_test, test_id=test.id.to_numpy(np.int64))
print(x_train.shape, x_test.shape, out, f"{out.stat().st_size / 1e6:.1f} MB")
