"""Train one model on the packed CIFAR-10 data and save everything predict.py and the ledger need.

A run directory holds config.json, log.jsonl (one line per epoch), last.pt (resume point), model.pt (final weights,
EMA if enabled), val_logits.npy / test_logits.npy (flip-TTA averaged) and summary.json. Re-running the same command
resumes from last.pt, so a reclaimed HPC node only costs the epochs since the last checkpoint.

Examples:
  python src/train.py --arch r18w42 --epochs 200 --out runs/E01_r18w42_base
  python src/train.py --arch r18w42 --val 0 --out runs/F01_r18w42_full      # train on all 50k for a final model
  python src/train.py --arch r18w42 --teacher runs/E05_wrn28_10_T --kd 0.9 --out runs/E06_kd
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from models import PARAM_LIMIT, build, n_params

MEAN = (0.4914, 0.4822, 0.4465)  # measured on the provided train set (float64), equal to standard CIFAR-10
STD = (0.2470, 0.2435, 0.2616)
ROOT = Path(__file__).resolve().parent.parent


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="r18w42")
    p.add_argument("--block", default=None, help="override block type: pre | post")
    p.add_argument("--drop", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1, help="peak LR for batch size 128; scaled linearly with --bs")
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--warmup", type=float, default=5, help="warmup epochs")
    p.add_argument("--opt", default="sgd", choices=["sgd", "adamw"])
    p.add_argument("--ls", type=float, default=0.0, help="label smoothing")
    p.add_argument("--aug", default="basic", choices=["basic", "ta", "ra", "aa"],
                   help="crop+flip, plus TrivialAugmentWide / RandAugment / AutoAugment(CIFAR10)")
    p.add_argument("--cutout", type=float, default=0.0, help="RandomErasing probability (square-ish holes)")
    p.add_argument("--mix", default="none", choices=["none", "mixup", "cutmix", "both"])
    p.add_argument("--mix-alpha", type=float, default=1.0)
    p.add_argument("--mix-p", type=float, default=1.0, help="fraction of batches that get mixed")
    p.add_argument("--mix-off", type=int, default=0, help="turn mixing off for the last N epochs")
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay per step, e.g. 0.999; 0 disables")
    p.add_argument("--sam", type=float, default=0.0, help="SAM rho, e.g. 0.05; 0 disables (doubles the cost)")
    p.add_argument("--teacher", nargs="*", default=[], help="run dirs whose model.pt are averaged as the KD teacher")
    p.add_argument("--kd", type=float, default=0.0, help="weight on the KD loss (1 - kd on the hard-label loss)")
    p.add_argument("--kd-t", type=float, default=4.0, help="KD temperature")
    p.add_argument("--val", type=int, default=5000, help="stratified held-out size (0 = train on all 50k)")
    p.add_argument("--subset", type=int, default=0, help="train on only this many images (smoke tests)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--data", default=str(ROOT / "data" / "cifar_pack.npz"))
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt-every", type=int, default=2)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--allow-over-limit", action="store_true", help="for teachers only; never for a submission")
    return p.parse_args(argv)


def val_split(y, n_val, seed=0):
    """Fixed stratified split. Seed 0 is shared by every run so held-out scores are comparable."""
    if n_val == 0:
        return np.arange(len(y)), np.array([], dtype=np.int64)
    rng = np.random.default_rng(seed)
    per = n_val // 10
    val = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:per] for c in range(10)])
    train = np.setdiff1d(np.arange(len(y)), val)
    return train, np.sort(val)


class ImgSet(Dataset):
    def __init__(self, x, y, tf):
        self.x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()  # uint8 NCHW
        self.y = torch.from_numpy(y)
        self.tf = tf

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.tf(self.x[i]), self.y[i]


def train_transform(a):
    t = [v2.RandomCrop(32, padding=4, padding_mode="reflect"), v2.RandomHorizontalFlip()]
    if a.aug == "ta":
        t.append(v2.TrivialAugmentWide())
    elif a.aug == "ra":
        t.append(v2.RandAugment(num_ops=2, magnitude=9))
    elif a.aug == "aa":
        t.append(v2.AutoAugment(v2.AutoAugmentPolicy.CIFAR10))
    t += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    if a.cutout > 0:
        t.append(v2.RandomErasing(p=a.cutout, scale=(0.0625, 0.25), ratio=(0.5, 2.0), value=0))
    return v2.Compose(t)


def to_input(x_uint8, device):
    x = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).to(device).float().div_(255)
    m = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return ((x - m) / s).contiguous(memory_format=torch.channels_last)


def mix_batch(x, y, a, epoch):
    """Returns inputs, the two label sets and the weight on the first one."""
    if a.mix == "none" or epoch >= a.epochs - a.mix_off or np.random.rand() > a.mix_p:
        return x, y, y, 1.0
    lam = float(np.random.beta(a.mix_alpha, a.mix_alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    kind = a.mix if a.mix != "both" else ("mixup" if np.random.rand() < 0.5 else "cutmix")
    if kind == "mixup":
        x = lam * x + (1 - lam) * x[perm]
    else:
        h, w = x.shape[2:]
        rh, rw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
        cy, cx = np.random.randint(h), np.random.randint(w)
        y0, y1, x0, x1 = max(cy - rh // 2, 0), min(cy + rh // 2, h), max(cx - rw // 2, 0), min(cx + rw // 2, w)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)
    return x, y, y[perm], lam


@torch.no_grad()
def predict_logits(model, x_uint8, device, bs=1000):
    """Logits averaged over the identity and a horizontal flip."""
    model.eval()
    out = []
    for i in range(0, len(x_uint8), bs):
        xb = to_input(x_uint8[i:i + bs], device)
        with autocast(device):
            lo = model(xb).float() + model(torch.flip(xb, dims=[3])).float()
        out.append((lo / 2).cpu())
    return torch.cat(out).numpy()


def autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast(device.type, enabled=False)


def load_run_model(run_dir, device):
    cfg = json.load(open(Path(run_dir) / "config.json"))
    m = build(cfg["arch"], **model_kwargs(cfg))
    m.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location="cpu"))
    return m.to(device).to(memory_format=torch.channels_last).eval()


def model_kwargs(cfg):
    kw = {"drop": cfg.get("drop", 0.0)}
    if cfg.get("block"):
        kw["block"] = cfg["block"]
    return kw


class SAM:
    """Sharpness-aware minimization (Foret et al. 2021) around any base optimizer."""

    def __init__(self, params, base, rho):
        self.params, self.base, self.rho = [p for p in params if p.requires_grad], base, rho

    @torch.no_grad()
    def first_step(self):
        grads = [p.grad for p in self.params if p.grad is not None]
        norm = torch.norm(torch.stack([g.norm(2) for g in grads]), 2) + 1e-12
        self.eps = []
        for p in self.params:
            e = None if p.grad is None else p.grad * (self.rho / norm)
            if e is not None:
                p.add_(e)
            self.eps.append(e)

    @torch.no_grad()
    def second_step(self):
        for p, e in zip(self.params, self.eps):
            if e is not None:
                p.sub_(e)
        self.base.step()


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True

    d = np.load(a.data)
    x_all, y_all, x_test = d["x_train"], d["y_train"], d["x_test"]
    tr_idx, va_idx = val_split(y_all, a.val)
    if a.subset:
        tr_idx = np.random.default_rng(a.seed).permutation(tr_idx)[:a.subset]
    loader = DataLoader(ImgSet(x_all[tr_idx], y_all[tr_idx], train_transform(a)), batch_size=a.bs, shuffle=True,
                        drop_last=True, num_workers=a.workers, pin_memory=device.type == "cuda",
                        persistent_workers=a.workers > 0)

    model = build(a.arch, **model_kwargs(vars(a))).to(device).to(memory_format=torch.channels_last)
    params = n_params(model)
    if params > PARAM_LIMIT and not a.allow_over_limit:
        raise SystemExit(f"{a.arch} has {params:,} parameters, over the {PARAM_LIMIT:,} limit")
    cfg = vars(a) | {"params": params, "n_train": len(tr_idx), "n_val": len(va_idx), "device": str(device)}
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    print(f"{a.arch}: {params:,} params | train {len(tr_idx)} val {len(va_idx)} | {device}", flush=True)

    teachers = [load_run_model(t, device) for t in a.teacher]
    lr = a.lr * a.bs / 128
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    groups = [{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}]
    if a.opt == "sgd":
        opt = torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)
    else:
        opt = torch.optim.AdamW(groups, lr=lr)
    sam = SAM(model.parameters(), opt, a.sam) if a.sam > 0 else None
    steps_per_epoch = len(loader)
    total, warm = a.epochs * steps_per_epoch, int(a.warmup * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    ema = None
    if a.ema > 0:
        ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema),
                                                  use_buffers=True)

    start = 0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ema is not None:
            ema.load_state_dict(ck["ema"])
        start = ck["epoch"]
        torch.set_rng_state(ck["rng"].cpu())
        print(f"resumed at epoch {start}", flush=True)

    fwd = model if (a.no_compile or device.type != "cuda") else torch.compile(model)

    def loss_fn(logits, ya, yb, lam, xb):
        hard = lam * F.cross_entropy(logits, ya, label_smoothing=a.ls) + \
            (1 - lam) * F.cross_entropy(logits, yb, label_smoothing=a.ls)
        if not teachers:
            return hard
        with torch.no_grad():
            t = torch.stack([tm(xb).float() for tm in teachers]).mean(0)
        T = a.kd_t
        soft = F.kl_div(F.log_softmax(logits.float() / T, 1), F.softmax(t / T, 1), reduction="batchmean") * T * T
        return (1 - a.kd) * hard + a.kd * soft

    log = open(out / "log.jsonl", "a")
    for epoch in range(start, a.epochs):
        model.train()
        t0, tot_loss, n_seen = time.time(), 0.0, 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            yb = yb.to(device, non_blocking=True)
            xb, ya, yb2, lam = mix_batch(xb, yb, a, epoch)
            with autocast(device):
                loss = loss_fn(fwd(xb), ya, yb2, lam, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if sam is not None:
                sam.first_step()
                with autocast(device):
                    loss_fn(fwd(xb), ya, yb2, lam, xb).backward()
                sam.second_step()
            else:
                opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            tot_loss += loss.item() * xb.size(0)
            n_seen += xb.size(0)
        sec = time.time() - t0
        rec = {"epoch": epoch + 1, "loss": tot_loss / n_seen, "lr": sched.get_last_lr()[0], "sec": sec,
               "eta_min": round(sec * (a.epochs - epoch - 1) / 60, 1)}
        last = epoch + 1 == a.epochs
        if len(va_idx) and ((epoch + 1) % 10 == 0 or last):
            rec["val"] = float((predict_logits(model, x_all[va_idx], device).argmax(1) == y_all[va_idx]).mean())
            if ema is not None:
                rec["val_ema"] = float((predict_logits(ema.module, x_all[va_idx], device).argmax(1) == y_all[va_idx]).mean())
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if (epoch + 1) % a.ckpt_every == 0 or last:
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                  "epoch": epoch + 1, "rng": torch.get_rng_state()}
            if ema is not None:
                ck["ema"] = ema.state_dict()
            torch.save(ck, out / "last.pt.tmp")
            os.replace(out / "last.pt.tmp", out / "last.pt")

    final = ema.module if ema is not None else model
    torch.save(final.state_dict(), out / "model.pt")
    summary = {"name": out.name, "arch": a.arch, "params": params, "epochs": a.epochs}
    if len(va_idx):
        vl = predict_logits(final, x_all[va_idx], device)
        np.save(out / "val_logits.npy", vl)
        summary["val_acc_tta"] = float((vl.argmax(1) == y_all[va_idx]).mean())
    np.save(out / "test_logits.npy", predict_logits(final, x_test, device))
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main(get_args())
