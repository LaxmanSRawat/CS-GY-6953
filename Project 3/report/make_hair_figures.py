"""Figures for the hair section of the report (report/hair.tex). Run from Project 3/:

    python report/make_hair_figures.py

Reads runs/hair/*/log.jsonl, results/hair/bench/{curves.pt,results.csv} and results/hair/video/hair_h300_20it.mp4,
and writes report/figs/hair_convergence.png, hair_training.png and hair_frame.png.
"""
import csv
import json
import subprocess
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

FIGS = Path("report/figs")
NAMES = {"scratch": "from scratch", "ft_cloth": "fine-tuned from cloth", "ft_lc": "fine-tuned from liquid crystal"}
COLORS = {"scratch": "#1b9e77", "ft_cloth": "#d95f02", "ft_lc": "#7570b3", "L-BFGS": "#444444", "tuned GD": "#e7298a"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def convergence():
    data = torch.load("results/hair/bench/curves.pt", weights_only=True)["curves"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(data[("main", "L-BFGS", "-")], color=COLORS["L-BFGS"], lw=2.2, label="L-BFGS")
    for v in NAMES:
        curves = torch.stack([data[("main", "learned", f"{v}_s{s}")] for s in range(3)]).double()
        for c in curves:
            ax.plot(c, color=COLORS[v], lw=0.7, alpha=0.3)
        ax.plot(curves.median(0).values, color=COLORS[v], lw=2.2, label=f"learned, {NAMES[v]}")
    gd = [(int(r["iterations"]), float(r["median"])) for r in csv.DictReader(open("results/hair/bench/results.csv"))
          if r["setting"] == "main" and r["solver"] == "tuned GD"]
    ax.plot(*zip(*gd), "o", color=COLORS["tuned GD"], label="gradient descent, re-tuned per budget")
    ax.set(yscale="log", xlabel="Iterations (gradient evaluations)", ylabel="Relative gradient norm (median)",
           title="Hair, one time step from 16 random test styles (stiffness 300)")
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "hair_convergence.png", dpi=200)


def training():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    for v in NAMES:
        for s in range(3):
            log = [json.loads(x) for x in open(f"runs/hair/{v}_s{s}/log.jsonl")]
            steps = [r["step"] for r in log]
            res = [min(r["val_res@150"], 10.0) for r in log]                   # blow-ups drawn at the top
            undone = [min(r["val_sim_undone"], 1.0) if r["val_sim_undone"] == r["val_sim_undone"] else 1.0 for r in log]
            label = NAMES[v] if s == 0 else None
            axes[0].plot(steps, res, color=COLORS[v], lw=1.3, alpha=0.85, label=label)
            axes[1].plot(steps, undone, color=COLORS[v], lw=1.3, alpha=0.85, label=label)
    axes[0].set(yscale="log", xlabel="Training step", ylabel="Relative gradient norm",
                title="Validation: one step, 150 iterations")
    axes[1].set(yscale="log", xlabel="Training step", ylabel="Share of each step left undone",
                title="Validation: simulation, 20 iterations per step")
    for ax in axes:
        style(ax)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "hair_training.png", dpi=200)


def frame(at=5.0):
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", str(at), "-i",
                    "results/hair/video/hair_h300_20it.mp4", "-frames:v", "1", str(FIGS / "hair_frame.png")], check=True)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    convergence()
    training()
    frame()
    print("wrote", ", ".join(str(p) for p in sorted(FIGS.glob("hair_*.png"))))
