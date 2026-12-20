"""Score one or more trained models against classical solvers on held-out test problems.

    python -m nedo_lc.evaluate --runs runs/base_s0 runs/base_s1 --out results/main --fixes

Gradient descent is tuned on VALIDATION problems, separately for every setting and every budget, which
is generous to it: the learned solver gets no per-setting tuning.

Two quality measures are saved, because the landscape has many local minima:
  median, worst, best   relative gradient norm: how well the solver converged to SOME minimum
  energy_gap            median of (energy - E_ref) / E_ref, where E_ref is the energy L-BFGS reaches on the
                        same problem at the largest budget. Negative = a better minimum than L-BFGS found.
"""
import argparse
import csv
import time
from pathlib import Path

import torch

from .model import load_model
from .problem import fixed_problem
from .solvers import solve_gd, solve_hybrid, solve_lbfgs, solve_learned, tune_gd
from .train import pick_device

BUDGETS = (30, 60, 150, 300, 500)
# name: (grid, kappa, beta). "main" lies inside the training range; the others leave it on purpose.
SETTINGS = {
    "main": (32, 30.0, 1.0), "soft": (32, 3.0, 1.0),
    "stiff_x10": (32, 300.0, 1.0), "order_x10": (32, 30.0, 10.0),
    "grid64": (64, 30.0, 1.0), "grid128": (128, 30.0, 1.0),
}
FIXES = {
    "learned": lambda p, m, k: solve_learned(p, m, k),
    "learned+cap": lambda p, m, k: solve_learned(p, m, k, max_step=0.3),
    "learned+safeguard": lambda p, m, k: solve_learned(p, m, k, safeguard=True),
    "learned+L-BFGS": lambda p, m, k: solve_hybrid(p, m, k, switch=30),
}


def timed(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - start


def summarise(residual):
    """Median over problems. A problem counts as failed if it blew up or ended worse than it began."""
    r = residual.double()
    return {"median": r.median().item(), "worst": r.max().item(), "best": r.min().item(),
            "failed": (~torch.isfinite(r) | (r > 1)).double().mean().item()}


def evaluate(run_dirs, out, settings=("main",), batch=16, fixes=False, device=None, budgets=BUDGETS):
    device, out = pick_device(device), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    models = {Path(r).name: load_model(Path(r) / "model.pt", device) for r in run_dirs}
    kinds = {ckpt["config"]["kind"] for _, ckpt in models.values()}
    if len(kinds) != 1:
        raise ValueError(f"evaluate runs trained on one energy at a time, got {sorted(kinds)}")
    kind, K = kinds.pop(), max(budgets)
    rows, curves = [], {}

    for setting in settings:
        grid, kappa, beta = SETTINGS[setting]
        count = batch if grid <= 64 else min(batch, 4)
        test = fixed_problem("test", count, grid, kappa, beta, kind).to(device)
        val = fixed_problem("val", min(8, count), grid, kappa, beta, kind).to(device)

        def add_row(solver, run, b, trace, ms):
            gap = (trace.energy[b] - reference) / reference      # energies are sums of squares, so > 0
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
    torch.save({"curves": curves, "budgets": list(budgets), "kind": kind}, out / "curves.pt")
    print_table(rows, budgets)
    return rows, curves


def print_table(rows, budgets):
    """Each run's median residual, then the median over training seeds of the same variant."""
    cells = {}
    gaps = {}
    for r in rows:
        key = (r["setting"], r["run"].rsplit("_s", 1)[0], r["solver"])
        cells.setdefault(key, {}).setdefault(r["iterations"], []).append(r["median"])
        if r["iterations"] == max(budgets):
            gaps.setdefault(key, []).append(r["energy_gap"])
    print(f"\n{'setting':<11}{'variant':<16}{'solver':<20}" + "".join(f"{'@' + str(b):>10}" for b in budgets) + f"{'energy gap':>13}")
    for (setting, variant, solver), by_budget in cells.items():
        print(f"{setting:<11}{variant:<16}{solver:<20}" + "".join(
            f"{torch.tensor(by_budget[b], dtype=torch.float64).median().item():>10.1e}" for b in budgets)
              + f"{torch.tensor(gaps[(setting, variant, solver)]).median().item():>+13.2%}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--settings", nargs="+", default=["main"], choices=list(SETTINGS))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--fixes", action="store_true", help="also run the stability fixes")
    p.add_argument("--device")
    a = p.parse_args()
    evaluate(a.runs, a.out, a.settings, a.batch, a.fixes, a.device)


if __name__ == "__main__":
    main()
