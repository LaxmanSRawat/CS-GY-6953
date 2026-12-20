"""Side-by-side simulation videos: every solver gets the same iteration budget per time step.

    python -m nedo_lc.video simulate --out results/video/main.pt
    python -m nedo_lc.video render --sim results/video/main.pt --out results/video/main.mp4

Each solver carries its own state from one time step to the next, so solve errors accumulate as they
would in a real simulation. The top-left panel is a reference: L-BFGS run almost to convergence.

Quality is measured per time step, independently of the path each solver took. After a solver finishes a
step, L-BFGS polishes its result to the nearest minimum n*. The score is

    undone = (G(n_solver) - G(n*)) / (G(n_input) - G(n*))

the share of this step's possible energy drop that the solver left undone: 0 is a perfect solve, 1 means
no progress, above 1 means the step made things worse.
"""
import argparse
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .model import load_model, load_nedo_cloth_weights
from .problem import Problem, fixed_problem
from .solvers import solve_gd, solve_hybrid, solve_lbfgs, solve_learned, tune_gd

CLOTH = "external/nedo/checkpoints/2026-12-05.pt"


def solver_table(kind, budget, kappa, beta, grid, cloth_path):
    """(title, subtitle, function(problem) -> trace). Learned solvers use seed 0 unless noted."""
    hp = tune_gd(fixed_problem("val", 4, grid, kappa, beta, kind), [budget])[budget]
    m = {k: load_model(f"runs/{k}/model.pt")[0] for k in
         ("main/base_s0", "ablation/history3_s0", "ablation/no_history_s0", "optimizer/adamw_lr1e-3_s1")}
    table = [
        ("Reference", "L-BFGS, 300 iter.", lambda p: solve_lbfgs(p, 300)),
        ("Gradient descent", f"tuned, momentum {hp['momentum']}", lambda p: solve_gd(p, budget, **hp)),
        ("L-BFGS", "classical", lambda p: solve_lbfgs(p, budget)),
    ]
    if cloth_path and Path(cloth_path).exists():
        cloth = load_nedo_cloth_weights(cloth_path).eval()
        table.append(("NeDO cloth model", "not retrained", lambda p: solve_learned(p, cloth, budget)))
    table += [
        ("Learned: ours", "Muon, base", lambda p: solve_learned(p, m["main/base_s0"], budget)),
        ("Learned: 3-step memory", "ablation", lambda p: solve_learned(p, m["ablation/history3_s0"], budget)),
        ("Learned: no memory", "ablation", lambda p: solve_learned(p, m["ablation/no_history_s0"], budget)),
        ("Learned: AdamW", "unstable seed", lambda p: solve_learned(p, m["optimizer/adamw_lr1e-3_s1"], budget)),
    ]
    return table


def physical_energy(problem, n):
    """Elastic + order energy per node, without the time-step term: what coarsening lowers."""
    still = Problem(n, problem.kappa * 0 + 1, problem.beta, problem.kind)
    return (still.energy(n).item()) / n[0, ..., 0].numel()


@torch.no_grad()
def simulate(out, kind="nematic", grid=96, kappa=10.0, beta=1.0, steps=120, budget=20, cloth_path=CLOTH,
             polish=150):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    start = fixed_problem("test", 1, grid, kappa, beta, kind)
    table = solver_table(kind, budget, kappa, beta, grid, cloth_path)
    frames = np.zeros((len(table), steps + 1, grid, grid, 3), np.float16)
    undone = np.full((len(table), steps + 1), np.nan)
    energy = np.full((len(table), steps + 1), np.nan)
    for i, (title, _, solve) in enumerate(table):
        t0, n = time.time(), start.n0
        frames[i, 0] = n[0].numpy()
        energy[i, 0] = physical_energy(start, n)
        for s in range(1, steps + 1):
            p = Problem(n, start.kappa, start.beta, kind)
            trace = solve(p)
            n = trace.n
            ok = bool(torch.isfinite(n).all()) and n.abs().max() < 1e3
            frames[i, s] = n[0].numpy() if ok else np.nan
            if ok and title != "Reference":
                g_in, g_out = p.energy(p.n0).item(), p.energy(n).item()
                g_star = min(p.energy(solve_lbfgs(p, polish, n=n).n).item(), g_out)
                undone[i, s] = (g_out - g_star) / max(g_in - g_star, 1e-300)
            elif ok:
                undone[i, s] = 0.0
            energy[i, s] = physical_energy(start, n) if ok else np.nan
            if not ok:                                  # diverged: keep showing it as failed
                frames[i, s:] = np.nan
                undone[i, s:] = np.inf
                break
        print(f"{title}: {time.time() - t0:.0f} s", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(frames=frames, undone=undone, energy=energy, polish=polish, titles=[t[0] for t in table],
                    subtitles=[t[1] for t in table], kind=kind, grid=grid, kappa=kappa, beta=beta,
                    steps=steps, budget=budget), out)


def schlieren(n):
    """Crossed-polariser brightness sin^2(2 phi) times in-plane tilt. n and -n look the same."""
    with np.errstate(invalid="ignore"):
        u = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        return (2 * u[..., 0] * u[..., 1]) ** 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--out", required=True)
    for k, v in dict(kind="nematic", grid=96, kappa=10.0, beta=1.0, steps=120, budget=20, cloth=CLOTH).items():
        s.add_argument(f"--{k}", type=type(v), default=v)
    r = sub.add_parser("render")
    r.add_argument("--sim", required=True)
    r.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "simulate":
        simulate(a.out, a.kind, a.grid, a.kappa, a.beta, a.steps, a.budget, a.cloth)
    else:
        from .video_render import render
        render(a.sim, a.out)


if __name__ == "__main__":
    main()
