"""The two report videos (crystal and hair): the test simulations behind the report's scores, in plain words.

    python -m nedo_lc.report_video simulate crystal --solver lbfgs     # one file per solver; see SOLVERS
    python -m nedo_lc.report_video check crystal                       # compare with the published scores
    python -m nedo_lc.report_video render crystal --out results/videos/report_crystal.mp4

The simulations are the 8 test simulations of rollout.py (f30) and hair_eval.py (h300), 20 iterations per time
step, run through the same rollout functions, but scored at every time step and with every state kept.
"""
import argparse
import time
from pathlib import Path

import torch

SIMS = Path("results/videos/sims")
CLOTH = "external/nedo/checkpoints/2026-12-05.pt"
BUDGET = 20
# key: (kind of solver, model folder, memory carried, safeguard). Classical solvers use the memory choice that
# scores better in the published tables.
SOLVERS = {
    "crystal": {
        "lbfgs": ("lbfgs", None, False, False),
        "gd": ("gd", None, True, False),
        "field": ("learned", "runs/field/nedo_field_s0", True, False),
        "nofield": ("learned", "runs/nedo/nedo_full_s0", True, False),
        "nofield_safe": ("learned", "runs/nedo/nedo_full_s0", True, True),
    },
    "hair": {
        "lbfgs": ("lbfgs", None, True, False),
        "gd": ("gd", None, False, False),
        "scratch": ("learned", "runs/hair/scratch_s0", True, False),
        "cloth_untrained": ("learned", CLOTH, True, False),
        "crystal_untrained": ("learned", "runs/nedo/nedo_full_s0", True, False),
    },
}
STEPS = {"crystal": 60, "hair": 240}


def simulate(system, key, device="cpu"):
    from . import hair_eval, rollout
    from .model import load_model, load_nedo_cloth_weights
    from .solvers import solve_gd, solve_lbfgs, solve_learned
    kind, path, carry, safe = SOLVERS[system][key]
    steps, began = STEPS[system], time.time()
    if kind == "gd":
        if system == "crystal":
            grid, kappa, beta, strength = rollout.SETTINGS["f30"]
            hp = rollout.tune_gd_in_simulation(BUDGET, grid, kappa, beta, carry=carry, device=device, strength=strength)
        else:
            hp = hair_eval.tune_gd_in_simulation(BUDGET, "h300", carry=carry, device=device)
        print("tuned on validation simulations:", hp, flush=True)
        solve = lambda p, st: solve_gd(p, BUDGET, **hp, state=st)
    elif kind == "lbfgs":
        solve = lambda p, st: solve_lbfgs(p, BUDGET, state=st)
    else:
        model = load_nedo_cloth_weights(path).to(device).eval() if path == CLOTH else load_model(f"{path}/model.pt", device)[0]
        solve = lambda p, st: solve_learned(p, model, BUDGET, state=st, safeguard=safe)
    if system == "crystal":
        grid, kappa, beta, strength = rollout.SETTINGS["f30"]
        start = rollout.fixed_problem("test", 8, grid, kappa, beta).to(device)
        field = rollout.display_field("test", 8, grid, strength, dtype=start.n0.dtype, device=device)
        frames = [start.n0.float().cpu()]

        def keep(p, st):
            trace = solve(p, st)
            frames.append(trace.n.float().cpu())
            return trace
        r = rollout.rollout(start, keep, steps, carry=carry, score_every=1, polish=500, field=field)
        frames = torch.stack(frames, 1)                                            # (8, steps + 1, N, N, 3)
    else:
        sim = hair_eval.fixed_hair("test", 8, *hair_eval.SIM["h300"]).to(device)
        r = hair_eval.rollout(sim, solve, steps, carry=carry, score_every=1, trajectory=True)
        frames = r["frames"]                                                       # (8, steps, S, M + 1, 3)
    SIMS.mkdir(parents=True, exist_ok=True)
    torch.save({"frames": frames.half() if system == "crystal" else frames, "undone": r["undone"].cpu(),
                "failed": r["failed"].cpu()}, SIMS / f"report_{system}_{key}.pt")
    print(f"{system} {key}: {time.time() - began:.0f} s", flush=True)
    check(system, [key])


def failure_step(undone):
    """First time step (1, 2, ...) at which each simulation has blown up; 0 if it never does."""
    bad = torch.isinf(undone)
    return torch.where(bad.any(0), bad.int().argmax(0) + 1, 0)


def check(system, keys=None):
    """Median over the scored steps (6, 12, ..., 60), as in the published tables, and each simulation's own."""
    for key in keys or SOLVERS[system]:
        u = torch.load(SIMS / f"report_{system}_{key}.pt", weights_only=True)["undone"]
        scored = u[5:60:6]
        print(f"{system:<8}{key:<18} as published {scored.nanmedian().item():8.2%}   every step {u.nanmedian().item():8.2%}   "
              f"per simulation {' '.join(f'{v:.1%}' for v in u.nanmedian(0).values.tolist())}   "
              f"blew up at step {failure_step(u).tolist()}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["simulate", "check", "render"])
    p.add_argument("system", choices=list(SOLVERS))
    p.add_argument("--solver")
    p.add_argument("--out")
    a = p.parse_args()
    if a.mode == "simulate":
        simulate(a.system, a.solver)
    elif a.mode == "check":
        check(a.system)
    else:
        from .report_video_render import render
        render(a.system, a.out or f"results/videos/report_{a.system}.mp4")


if __name__ == "__main__":
    main()
