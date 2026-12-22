"""Figures of the report (report/report.tex). Run from Project 3/:

    python report/make_report_figures.py

overview and failures need results/videos/sims/report_*.pt (not committed, 5 to 15 minutes each on a laptop:
`python -m nedo_lc.report_video simulate SYSTEM --solver NAME`); the others read committed results only.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nedo_lc.hair import RADIUS  # noqa: E402
from nedo_lc.video import schlieren  # noqa: E402

FIGS, SIMS = Path("report/figs"), Path("results/videos/sims")
BLUE, ORANGE, GREEN, PINK, OCHRE = "#2a78d6", "#e76624", "#00a888", "#e24d8b", "#d28e05"
INK, MUTED, BAD = "#1b1b1b", "#5f5f5f", "#b3261e"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.grid.axis": "y", "legend.frameon": False,
                     "axes.edgecolor": "#9a9a9a", "xtick.color": MUTED, "ytick.color": MUTED})
PERCENT = matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g}%")


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight", dpi=220)
    fig.savefig(f"{sys.argv[1]}/{name}.png", bbox_inches="tight", dpi=130) if len(sys.argv) > 1 else None
    plt.close(fig)


def sim(system, key):
    return torch.load(SIMS / f"report_{system}_{key}.pt", weights_only=True)


def percent_axis(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(PERCENT)
    ax.minorticks_off()


def draw_crystal(ax, data, step, index=0):
    ax.imshow(schlieren(data["frames"][index, step].float().numpy()), cmap="gray", vmin=0, vmax=1, interpolation="bicubic")
    ax.set_axis_off()


def draw_hair(ax, data, step, index=0, half=19):
    f = data["frames"][index, step - 1].numpy()
    c = f[0, -1]
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 30), np.linspace(0, np.pi, 16), indexing="ij")
    ball = RADIUS * np.stack((np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)))
    ax.plot_surface(*(ball + c[:, None, None]), color="#e8c9a8", linewidth=0, zorder=1, rasterized=True)
    for strand in f[:, :-1]:
        ax.plot(*strand.T, color="#5b3a1e", lw=0.8, zorder=2, clip_on=False)
    ax.set(xlim=(c[0] - half, c[0] + half), ylim=(c[1] - half, c[1] + half), zlim=(c[2] - half - 3, c[2] + half - 3))
    ax.set_box_aspect((1, 1, 1), zoom=1.6)
    ax.view_init(elev=8, azim=-60)
    ax.set_axis_off()


def overview():
    fig = plt.figure(figsize=(7.0, 3.7))
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, 1.75), wspace=0.12, hspace=0.22)
    rows = (("crystal", "Liquid crystal", "field", 41), ("hair", "Hair", "scratch", 40))
    for r, (system, name, ours, step) in enumerate(rows):
        runs = {"L-BFGS": sim(system, "lbfgs"), "Learned solver": sim(system, ours), "Gradient descent": sim(system, "gd")}
        for c, solver in enumerate(("L-BFGS", "Learned solver")):
            ax = fig.add_subplot(grid[r, c], **({"projection": "3d", "computed_zorder": False} if system == "hair" else {}))
            (draw_crystal if system == "crystal" else draw_hair)(ax, runs[solver], step)
            if system == "crystal":
                ax.set_title(solver, fontsize=9, weight="bold")
            if c == 0:
                ax.text2D(-0.08, 0.5, name, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=9, weight="bold") \
                    if system == "hair" else ax.text(-0.08, 0.5, name, transform=ax.transAxes, rotation=90, va="center",
                                                     ha="center", fontsize=9, weight="bold")
        ax = fig.add_subplot(grid[r, 2])
        for solver, color in (("Gradient descent", ORANGE), ("L-BFGS", GREEN), ("Learned solver", BLUE)):
            u = runs[solver]["undone"][:60].median(1).values
            ax.plot(range(1, 61), u, color=color, lw=1.6, label=solver)
        percent_axis(ax)
        ax.set(xlim=(1, 60), ylim=((1e-2, 1) if system == "crystal" else (5e-3, 0.6)))
        ax.yaxis.tick_right()
        ax.spines["left"].set_visible(False)
        ax.set_title("Work left undone in each time step" if r == 0 else "", fontsize=9, weight="bold")
        if r == 0:
            ax.legend(loc="lower left", ncol=3, fontsize=7, handlelength=1.4, columnspacing=1)
        else:
            ax.set_xlabel("time step")
    save(fig, "overview")


def curves(ax, path, variants, gd_path, title):
    data = torch.load(path, weights_only=True)["curves"]
    ax.plot(data["main", "L-BFGS", "-"], color=GREEN, lw=1.7, label="L-BFGS")
    for run, name, color in variants:
        c = torch.stack([data["main", "learned", f"{run}_s{s}"] for s in range(3)]).double()
        ax.fill_between(range(c.shape[1]), c.min(0).values, c.max(0).values, color=color, alpha=0.18, lw=0)
        ax.plot(c.median(0).values, color=color, lw=1.7, label=name)
    gd = [(int(r["iterations"]), float(r["median"])) for r in csv.DictReader(open(gd_path))
          if r["setting"] == "main" and r["solver"] == "tuned GD"]
    ax.plot(*zip(*gd), "o", color=ORANGE, ms=4.5, label="Gradient descent, tuned for each budget")
    ax.set(yscale="log", xlim=(0, 505), xlabel="iterations", title=title)
    ax.legend(fontsize=6.8, loc="lower left", handlelength=1.5)


def convergence():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25))
    curves(axes[0], "results/gpu/s01_benchmark/curves.pt",
           [("base", "Learned, short training", PINK), ("nedo_full", "Learned, full NeDO training", BLUE)],
           "results/gpu/s01_benchmark/results.csv", "Liquid crystal")
    curves(axes[1], "results/hair/bench/curves.pt",
           [("scratch", "Learned, from scratch", BLUE), ("ft_lc", "Learned, pre-trained on crystal", OCHRE)],
           "results/hair/bench/results.csv", "Hair")
    axes[0].set_ylabel("remaining gradient (relative)")
    axes[0].set_ylim(1e-9, 1.5)
    axes[1].set_ylim(3e-8, 1.5)
    fig.tight_layout(w_pad=1.5)
    save(fig, "convergence")


def step_scores(folder, setting, solver):
    rows = [r for r in csv.DictReader(open(f"results/steps/{folder}/steps.csv")) if r["setting"] == setting and r["solver"] == solver]
    out = {}
    for r in rows:
        out.setdefault(r["memory"], {})[int(r["step"])] = float(r["undone"])
    return out


def who_wins_when():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0), sharey=True)
    for ax, setting, run, title in ((axes[0], "k30", "nedo_full", "No field: the crystal settles"),
                                    (axes[1], "f30", "nedo_field", "Switching field: it never settles")):
        lb = step_scores("classical", setting, "L-BFGS")
        steps = sorted(lb["reset"])
        ax.plot(steps, [min(lb["reset"][s], lb["carried"][s]) for s in steps], "-o", color=GREEN, ms=3, lw=1.6, label="L-BFGS (better memory choice)")
        for seed in range(3):
            u = step_scores(f"{run}_s{seed}", setting, "learned")["carried"]
            ax.plot(steps, [u[s] for s in steps], "-o", color=BLUE, ms=3, lw=1.3, alpha=0.8, label="Learned solver (3 trainings)" if seed == 0 else None)
        percent_axis(ax)
        ax.set(title=title, xlabel="time step", xticks=steps)
    axes[0].set_ylabel("left undone")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "who_wins_when")


def hair_training():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.95))
    for v, name, color in (("scratch", "From scratch", BLUE), ("ft_cloth", "Pre-trained on cloth", PINK), ("ft_lc", "Pre-trained on crystal", OCHRE)):
        for s in range(3):
            log = [json.loads(x) for x in open(f"runs/hair/{v}_s{s}/log.jsonl")]
            for ax, key, top in ((axes[0], "val_res@150", 10.0), (axes[1], "val_sim_undone", 1.0)):
                y = [min(r[key], top) if r[key] == r[key] else top for r in log]
                ax.plot([r["step"] / 1000 for r in log], y, color=color, lw=1.2, alpha=0.85, label=name if s == 0 else None)
    axes[0].set(yscale="log", xlabel="training steps (thousands)", title="Single time steps, 150 iterations", ylabel="remaining gradient")
    percent_axis(axes[1])
    axes[1].set(xlabel="training steps (thousands)", title="Simulations, 20 iterations per time step", ylabel="left undone")
    axes[0].legend(fontsize=7)
    fig.tight_layout(w_pad=1.5)
    save(fig, "hair_training")


def failures():
    fig = plt.figure(figsize=(7.0, 1.95))
    panels = (("crystal", "nofield", 16, "Trained without a field: last\nstate before it blows up", BAD),
              ("crystal", "field", 16, "Trained with switching fields:\nsame moment", INK),
              ("hair", "cloth_untrained", 2, "Trained only on cloth:\nblows up at time step 3", BAD),
              ("hair", "scratch", 2, "Trained on hair:\nsame moment", INK))
    for i, (system, key, step, title, color) in enumerate(panels):
        ax = fig.add_subplot(1, 4, i + 1, **({"projection": "3d", "computed_zorder": False} if system == "hair" else {}))
        (draw_crystal if system == "crystal" else draw_hair)(ax, sim(system, key), step)
        ax.set_title(title, fontsize=7.8, color=color)
    fig.subplots_adjust(wspace=0.08, left=0, right=1)
    save(fig, "failures")


if __name__ == "__main__":
    for make in (overview, convergence, who_wins_when, hair_training, failures):
        make()
        print("drew", make.__name__, flush=True)
