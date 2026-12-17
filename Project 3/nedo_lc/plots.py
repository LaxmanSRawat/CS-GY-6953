"""Figures for the report.

    python -m nedo_lc.plots convergence --results results/main --out results/main/convergence.png
    python -m nedo_lc.plots training --runs runs/horizon/* --out results/training.png
    python -m nedo_lc.plots texture --run runs/main/base_s0 --out results/texture.png
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .model import load_model
from .problem import Problem, fixed_problem
from .solvers import solve_lbfgs, solve_learned

COLORS = {"learned": "#2a6fbb", "learned+cap": "#c77d0a", "learned+safeguard": "#2e8b57",
          "learned+L-BFGS": "#8a4fbf", "L-BFGS": "#444444", "tuned GD": "#b03a3a"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def seed_group(name):
    return name.rsplit("_s", 1)[0]


def natural(name):
    """Sort key that puts h30 before h120."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(name))]


def convergence(results, out, setting="main"):
    """Residual against iterations: one thin line per training seed, thick line = median over seeds."""
    import csv
    data = torch.load(Path(results) / "curves.pt", weights_only=True)
    groups = {}
    for (s, solver, run), curve in data["curves"].items():
        if s == setting:
            groups.setdefault((solver, seed_group(run)), []).append(curve)
    variants = {v for _, v in groups if v != "-"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    palette = plt.get_cmap("viridis")
    names = sorted(variants, key=natural)
    for (solver, variant), curves in sorted(groups.items(), key=lambda kv: natural(kv[0][1])):
        several = len(variants) > 1 and variant != "-"
        color = palette(0.1 + 0.75 * names.index(variant) / max(1, len(names) - 1)) if several else COLORS[solver]
        stack = torch.stack(curves).double()
        if len(curves) > 1:
            for c in stack:
                ax.plot(c, color=color, alpha=0.25, linewidth=0.8)
        # The safeguard often never triggers, so it is dashed to keep the plain curve visible beneath it.
        dashed = solver == "learned+safeguard"
        ax.plot(stack.median(0).values, color=color, linewidth=1.6 if dashed else 2.4, linestyle="--" if dashed else "-", 
                label=f"{variant}: {solver}" if several else solver)
    with open(Path(results) / "results.csv") as f:
        gd = [(int(r["iterations"]), float(r["median"])) for r in csv.DictReader(f)
              if r["solver"] == "tuned GD" and r["setting"] == setting]
    ax.plot(*zip(*gd), "o", color=COLORS["tuned GD"], label="GD, re-tuned per budget")
    ax.set(yscale="log", xlabel="Iterations (gradient evaluations)", ylabel="Relative gradient norm",
           title=f"Convergence on test problems ({data['kind']}, {setting})")
    ax.set_ylim(top=10)
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    save(fig, out)


def training(runs, out):
    """Validation residual during training, after the shortest and the longest solve that was logged."""
    logs = {}
    for r in sorted(runs, key=natural):
        path = Path(r) / "log.jsonl"
        if path.exists():
            logs.setdefault(seed_group(Path(r).name), []).append([json.loads(x) for x in path.read_text().splitlines()])
    if not logs:
        raise SystemExit("no log.jsonl found in the given run folders")
    budgets = sorted(set.intersection(*({int(k.split("@")[1]) for k in row if k.startswith("val_res@")}
                                        for group in logs.values() for log in group for row in log)))
    if not budgets:
        raise SystemExit("the runs share no validation budget; use val_iterations of at least 30")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    palette = plt.get_cmap("viridis")
    for ax, k in zip(axes, (budgets[0], budgets[-1])):
        for i, (name, group) in enumerate(logs.items()):
            color = palette(0.1 + 0.75 * i / max(1, len(logs) - 1))
            for j, log in enumerate(group):
                ax.plot([r["step"] for r in log], [r[f"val_res@{k}"] for r in log], color=color, linewidth=1.4,
                        label=name if j == 0 else None)
        ax.set(yscale="log", xlabel="Training step", title=f"Validation, {k} iterations")
        style(ax)
    axes[0].set_ylim(top=min(axes[0].get_ylim()[1], 100))      # failed solves can reach 1e19; shared axis
    axes[0].set_ylabel("Relative gradient norm")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, out)


def schlieren(n):
    """Brightness under crossed polarisers, sin^2(2*phi) weighted by in-plane tilt. n and -n look the same."""
    u = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return (2 * u[..., 0] * u[..., 1]) ** 2


def texture(run, out, steps=6, size=96, kappa=10.0, beta=1.0, iterations=60):
    """Coarsening from a random state, as a microscope would show it. Top: learned. Bottom: L-BFGS.

    Each solver takes its own time steps, so the two can settle into different defect patterns."""
    model, ckpt = load_model(Path(run) / "model.pt")
    kind = ckpt["config"]["kind"]
    start = fixed_problem("test", 1, size, kappa, beta, kind)
    solvers = {"Learned + safeguard": lambda p: solve_learned(p, model, iterations, safeguard=True),
               "L-BFGS": lambda p: solve_lbfgs(p, iterations)}
    fig, axes = plt.subplots(2, steps, figsize=(2.1 * steps, 4.6))
    for row, (name, solve) in zip(axes, solvers.items()):
        n = start.n0
        for t, ax in enumerate(row):
            n = solve(Problem(n, start.kappa, start.beta, kind)).n
            ax.imshow(schlieren(n[0]), cmap="gray", vmin=0, vmax=1)
            ax.set(xticks=[], yticks=[])
            ax.set_title(f"time step {t + 1}", fontsize=9)
        row[0].set_ylabel(name)
    save(fig, out)


def save(fig, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="figure", required=True)
    c = sub.add_parser("convergence")
    c.add_argument("--results", required=True)
    c.add_argument("--setting", default="main")
    t = sub.add_parser("training")
    t.add_argument("--runs", nargs="+", required=True)
    x = sub.add_parser("texture")
    x.add_argument("--run", required=True)
    for s in (c, t, x):
        s.add_argument("--out", required=True)
    a = p.parse_args()
    if a.figure == "convergence":
        convergence(a.results, a.out, a.setting)
    elif a.figure == "training":
        training(a.runs, a.out)
    else:
        texture(a.run, a.out)


if __name__ == "__main__":
    main()
