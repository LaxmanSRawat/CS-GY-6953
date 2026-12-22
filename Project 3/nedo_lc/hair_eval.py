"""Score hair models against the classical solvers: the hair counterpart of evaluate.py and rollout.py.

    python -m nedo_lc.hair_eval bench --runs runs/hair/* --out results/hair/bench --fixes
    python -m nedo_lc.hair_eval sim   --runs runs/hair/* --out results/hair/sim --safeguard
    python -m nedo_lc.hair_eval sim   --runs runs/hair/scratch_s0 --out results/hair/video --settings h300 \
        --budgets 20 --steps 240 --batch 1 --save-trajectory     # positions for the video

bench: the first time step of a test simulation (random hair style, head starting to move), solved for up to
       500 iterations. Same scores and files as evaluate.py (results.csv, curves.pt), except the energy gap:
       hair energy can be negative (gravity), so the gap is (E - E_ref) / (E_start - E_ref), the share of
       the possible energy drop left, where E_ref is L-BFGS at 500 iterations. Negative = lower than L-BFGS.
sim:   whole simulations on moving heads, scored as in rollout.py: the share of each time step's possible
       energy drop left undone, against an L-BFGS polish of the solver's own result.

Gradient descent is tuned on VALIDATION problems (bench) or whole validation simulations (sim), separately for
every setting, budget and memory choice. Classical solvers also run with their memory carried between steps.
"""
import argparse
import csv
import time
from pathlib import Path

import torch

from .evaluate import BUDGETS, FIXES, print_table, summarise, timed
from .hair import HairProblem, fixed_hair
from .model import load_model
from .rollout import FIELDS, print_table as print_sim_table
from .solvers import GD_MOMENTA, GD_STEPS, solve_gd, solve_lbfgs, solve_learned

# Gradient descent's step grid, in units of 1 / lipschitz(). The crystal's grid stops at 4, and on hair the first
# scoring run picked 4 in simulations, so the best step may lie beyond it: hair searches further. Steps that
# blow up are ruled out, so a wider grid can only help gradient descent.
HAIR_GD_STEPS = GD_STEPS + (6.0, 8.0, 12.0, 16.0)


def edge_warning(params, where):
    if params["step"] == HAIR_GD_STEPS[-1]:
        print(f"WARNING: tuned GD chose the largest step in the grid ({where}); widen HAIR_GD_STEPS", flush=True)
    return params


def tune_gd(val_problem, budgets):
    """solvers.tune_gd with the wider hair grid: best step and momentum per budget on VALIDATION problems."""
    best = {}
    for step in HAIR_GD_STEPS:
        for momentum in GD_MOMENTA:
            medians = solve_gd(val_problem, max(budgets), step, momentum).residual.median(1).values
            for b in budgets:
                score = medians[b].item()
                if b not in best or score < best[b][0]:
                    best[b] = (score, {"step": step, "momentum": momentum})
    return {b: edge_warning(params, f"bench, {b} iterations") for b, (_, params) in best.items()}

# name: (strands, nodes per strand, kappa, bend, gravity). "main" lies inside the training range.
BENCH = {
    "main": (32, 32, 300.0, 0.1, 0.01), "soft": (32, 32, 30.0, 0.1, 0.01),
    "stiff_x10": (32, 32, 3000.0, 0.1, 0.01), "long": (32, 64, 300.0, 0.1, 0.01),
    "dense": (64, 32, 300.0, 0.1, 0.01),
}
SIM = {"h30": (32, 32, 30.0, 0.1, 0.01), "h300": (32, 32, 300.0, 0.1, 0.01),
       "h1000": (32, 32, 1000.0, 0.1, 0.01), "h3000": (32, 32, 3000.0, 0.1, 0.01)}


def load_models(run_dirs, device):
    models = {f"{Path(r).parent.name}/{Path(r).name}": load_model(Path(r) / "model.pt", device) for r in run_dirs}
    for run, (_, ckpt) in models.items():
        if ckpt.get("config", {}).get("kind") != "hair":
            raise ValueError(f"{run} was not trained on hair")
    return models


def bench(run_dirs, out, settings=("main",), batch=16, fixes=False, device=None, budgets=BUDGETS):
    from .train import pick_device
    device, out = pick_device(device), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    models = {Path(k).name: v for k, v in load_models(run_dirs, device).items()}
    K, rows, curves = max(budgets), [], {}
    for setting in settings:
        strands, nodes, kappa, bend, gravity = BENCH[setting]
        test = fixed_hair("test", batch, strands, nodes, kappa, bend, gravity).problem().to(device)
        val = fixed_hair("val", min(8, batch), strands, nodes, kappa, bend, gravity).problem().to(device)
        start = test.energy(test.n0)

        def add_row(solver, run, b, trace, ms):
            gap = (trace.energy[b] - reference) / (start - reference)
            rows.append(dict(setting=setting, solver=solver, run=run, iterations=b, ms_per_iteration=ms,
                             energy_gap=gap.median().item(), **summarise(trace.residual[b])))

        def record(solver, run, trace, seconds):
            curves[(setting, solver, run)] = trace.residual.median(1).values.cpu()
            for b in budgets:
                add_row(solver, run, b, trace, 1000 * seconds / (K + 1))

        solve_lbfgs(test, 3)                         # warm-up, so start-up costs are not timed
        for model, _ in models.values():
            solve_learned(test, model, 3)
        trace, sec = timed(lambda: solve_lbfgs(test, K), device)
        reference = trace.energy[-1]
        record("L-BFGS", "-", trace, sec)
        for b, hp in tune_gd(val, budgets).items():
            trace, sec = timed(lambda: solve_gd(test, b, **hp), device)
            add_row("tuned GD", "-", b, trace, 1000 * sec / (b + 1))
        for run, (model, _) in models.items():
            for name, solve in (FIXES if fixes else {"learned": FIXES["learned"]}).items():
                trace, sec = timed(lambda: solve(test, model, K), device)
                record(name, run, trace, sec)
        print(f"{setting}: done", flush=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    torch.save({"curves": curves, "budgets": list(budgets), "kind": "hair"}, out / "curves.pt")
    print_table(rows, budgets)
    return rows


@torch.no_grad()
def rollout(sim, solve, steps, carry=True, score_every=6, polish=150, trajectory=False):
    """Simulate `steps` time steps of a HairSim (changed in place). solve(problem, state) -> Trace.

    Same scores as rollout.rollout. A simulation that blows up (non-finite, or a node 1000 segment lengths
    away) is marked failed, scores inf from then on and is frozen where it was."""
    state, seconds, frames = None, 0.0, []
    failed = torch.zeros(sim.x.shape[0], dtype=torch.bool, device=sim.x.device)
    undone, residual = [], []
    for s in range(1, steps + 1):
        p = sim.problem()
        if p.n0.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        trace = solve(p, state)
        if p.n0.is_cuda:
            torch.cuda.synchronize()
        seconds += time.perf_counter() - t0
        state = trace.state if carry else None
        failed = failed | ~(torch.isfinite(trace.n) & (trace.n.abs() < 1e3)).flatten(1).all(1)
        x = torch.where(failed[:, None, None, None], sim.x, trace.n)
        if s % score_every == 0:
            g_in, g_out = p.energy(p.n0), p.energy(x)
            g_best = torch.minimum(p.energy(solve_lbfgs(p, polish, n=x).n), g_out)
            drop = g_in - g_best
            u = torch.where(drop > 1e-11 * g_in.abs(), (g_out - g_best) / drop, torch.nan)
            undone.append(torch.where(failed, torch.inf, u))
            residual.append(torch.where(failed, torch.inf, trace.residual[-1]))
        sim.advance(x, p)
        if trajectory:
            head = p.center[:, None, None].expand(-1, sim.x.shape[1], 1, 3).to(sim.x.dtype)
            frames.append(torch.cat((sim.x, head), 2).float().cpu())
    undone, residual = (torch.stack(v) if v else None for v in (undone, residual))
    return dict(undone=undone, residual=residual, failed=failed, seconds=seconds,
                frames=torch.stack(frames, 1) if trajectory else None)


@torch.no_grad()
def tune_gd_in_simulation(budget, setting, carry=False, starts=2, steps=36, device="cpu"):
    """Best step and momentum over whole VALIDATION simulations, all candidates in one batch, as in rollout.py."""
    grid_search = [(s, m) for s in HAIR_GD_STEPS for m in GD_MOMENTA]
    k = len(grid_search)
    one = fixed_hair("val", starts, *SIM[setting])
    sim = one.take(torch.arange(starts).repeat(k)).to(device)
    step, momentum = (torch.tensor(v, dtype=sim.x.dtype, device=device).repeat_interleave(starts) for v in zip(*grid_search))
    logs = []

    def solve(p, state):
        t = solve_gd(p, budget, step, momentum, state=state)
        logs.append(t.residual[-1].clamp_min(1e-12).log())
        return t

    failed = rollout(sim, solve, steps, carry=carry, score_every=steps + 1)["failed"]
    ranking = torch.where(failed, torch.inf, torch.stack(logs).nan_to_num(torch.inf).mean(0))
    best = ranking.reshape(k, starts).mean(1).argmin().item()
    return edge_warning(dict(zip(("step", "momentum"), grid_search[best])), f"{setting}, {budget} iterations")


def sim_score(run_dirs, out, settings=("h300", "h1000"), budgets=(20, 60), split="test", batch=8, steps=60,
              device=None, safeguard=False, save_trajectory=False):
    from .train import pick_device
    device, out = pick_device(device), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    models, rows, saved = load_models(run_dirs, device), [], {}
    for setting in settings:
        start = fixed_hair(split, batch, *SIM[setting]).to(device)
        for budget in budgets:
            gd = {c: tune_gd_in_simulation(budget, setting, c, device=device) for c in (True, False)}
            print(f"{setting}, {budget} iterations: tuned GD, memory carried {gd[True]}, reset {gd[False]}", flush=True)
            solvers = [("L-BFGS", "-", lambda p, st: solve_lbfgs(p, budget, state=st)), ("tuned GD", "-", None)]
            solvers += [("learned", run, lambda p, st, m=m: solve_learned(p, m, budget, state=st))
                        for run, (m, _) in models.items()]
            if safeguard:
                solvers += [("safeguard", run, lambda p, st, m=m: solve_learned(p, m, budget, state=st, safeguard=True))
                            for run, (m, _) in models.items()]
            for solver, run, solve in solvers:
                for memory in ("carried", "reset") if run == "-" else ("carried",):
                    carry = memory == "carried"
                    run_it = solve or (lambda p, st: solve_gd(p, budget, **gd[carry], state=st))
                    r = rollout(start.take(slice(None)).to(device), run_it, steps, carry=carry, trajectory=save_trajectory)
                    per_start = torch.nan_to_num(r["undone"], nan=0.0, posinf=torch.inf).sort(0).values
                    per_start = per_start[len(per_start) // 2]
                    rows.append(dict(zip(FIELDS, (
                        setting, budget, solver, run, memory, r["undone"].nanmedian().item(), per_start.max().item(),
                        r["residual"].median().item(), r["failed"].double().mean().item(),
                        1000 * r["seconds"] / (steps * (budget + 1))))))
                    if save_trajectory:
                        saved[f"{setting}/{budget}/{solver}/{run}/{memory}"] = r["frames"]
                with open(out / "sim.csv", "w", newline="") as f:       # rewritten as we go: safe to interrupt
                    w = csv.DictWriter(f, FIELDS)
                    w.writeheader()
                    w.writerows(rows)
            print(f"{setting}, {budget} iterations per step: done", flush=True)
    if save_trajectory:
        # frames: (B, steps, S, M + 1, 3); the last column of each strand row is the head centre at that step.
        torch.save({"frames": saved, "settings": {s: SIM[s] for s in settings}}, out / "trajectories.pt")
    print_sim_table(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["bench", "sim"])
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--settings", nargs="+")
    p.add_argument("--batch", type=int)
    p.add_argument("--fixes", action="store_true", help="bench: also run the stability fixes")
    p.add_argument("--budgets", nargs="+", type=int, default=[20, 60], help="sim: iterations per time step")
    p.add_argument("--split", default="test", choices=["val", "test"], help="sim: use val while developing")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--safeguard", action="store_true", help="sim: also run learned solvers with the safeguard")
    p.add_argument("--save-trajectory", action="store_true", help="sim: save every position, for the video")
    p.add_argument("--device")
    a = p.parse_args()
    if a.mode == "bench":
        bench(a.runs, a.out, a.settings or ["main"], a.batch or 16, a.fixes, a.device)
    else:
        sim_score(a.runs, a.out, a.settings or ["h300", "h1000"], a.budgets, a.split, a.batch or 8, a.steps,
                  a.device, a.safeguard, a.save_trajectory)


if __name__ == "__main__":
    main()
