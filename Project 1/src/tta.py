"""Shift TTA: save held-out and test log-probabilities averaged over a horizontal flip and 13 small shifts.

  python src/tta.py runs/E05_wrn28w58_400ep [...]          # writes val_logits_shift.npy and test_logits_shift.npy
  python src/predict.py runs/E05_wrn28w58_400ep --tta shift --tag S_x

On held-out (2026-11-03) this added +0.20 to E03a, +0.10 to E05 and +0.04 to T02 over flip-only TTA.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train import ROOT, load_run_model, to_input, val_split

SHIFTS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1), (2, 0), (-2, 0), (0, 2), (0, -2)]


def shift(x, dx, dy, pad=2):
    h, w = x.shape[-2:]
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    return xp[..., pad + dy:pad + dy + h, pad + dx:pad + dx + w]


@torch.no_grad()
def shift_logprobs(model, x_uint8, device, bs=500):
    out = []
    for i in range(0, len(x_uint8), bs):
        xb = to_input(x_uint8[i:i + bs], device)
        p = 0
        for s in SHIFTS:
            xs = shift(xb, *s)
            p = p + F.softmax(model(xs).float(), 1) + F.softmax(model(torch.flip(xs, dims=[3])).float(), 1)
        out.append(torch.log(p / (2 * len(SHIFTS))).cpu())
    return torch.cat(out).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--data", default=str(ROOT / "data" / "cifar_pack.npz"))
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    d = np.load(args.data)
    for r in map(Path, args.runs):
        cfg = json.load(open(r / "config.json"))
        model = load_run_model(r, device)
        _, va = val_split(d["y_train"], cfg["n_val"])
        if len(va):
            lv = shift_logprobs(model, d["x_train"][va], device)
            np.save(r / "val_logits_shift.npy", lv)
            print(r.name, "held-out shift TTA", float((lv.argmax(1) == d["y_train"][va]).mean()))
        np.save(r / "test_logits_shift.npy", shift_logprobs(model, d["x_test"], device))


if __name__ == "__main__":
    main()
