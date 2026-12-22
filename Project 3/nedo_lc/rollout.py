"""Score solvers inside a time-stepping simulation, the setting NeDO is built for.

    python -m nedo_lc.rollout --runs runs/main/* --out results/sim --split val

Every solver runs its own simulation from the same random starts, with the same number of iterations per
time step. Two scores per time step, both independent of the path a solver took:

    undone     share of the step's possible energy drop left undone. The best reachable energy comes from
               L-BFGS polishing the solver's own result (150 iterations, or 500 with a field, where 150 falls
               short). 0 = solved, 1 = no progress, above 1 = worse. Steps with nothing left to solve are
               skipped; simulations that blew up count as infinitely bad, they are not left out.
    residual   gradient norm after the step's last iteration, relative to the step's first.

Classical solvers run twice, with their memory carried from one time step to the next and with it reset, so
they get the same chance as the learned ones, which run carried (--learned-reset adds the other). Gradient
descent is tuned on whole VALIDATION simulations, separately for every setting, budget and memory choice,
because its best step for random starts is a poor one here.

out/sim.csv has one row per solver; out/steps.csv has the median share undone at each scored time step.
"""
import argparse
import csv
import time
from pathlib import Path

import torch

from .model import load_model
from .problem import Problem, display_field, fixed_problem
from .solvers import GD_MOMENTA, GD_STEPS, solve_gd, solve_lbfgs, solve_learned

# grid, kappa, beta, field strength. The f settings have an electric field whose pixels keep switching, so the
# crystal never settles; 0.05 makes the walls between pixels about 4 nodes wide.
SETTINGS = {"k10": (64, 10.0, 1.0, 0.0), "k30": (64, 30.0, 1.0, 0.0), "k300": (64, 300.0, 1.0, 0.0),
            "f10": (64, 10.0, 1.0, 0.05), "f30": (64, 30.0, 1.0, 0.05), "f100": (64, 100.0, 1.0, 0.05),
            "f300": (64, 300.0, 1.0, 0.05)}
FIELDS = ("setting", "budget", "solver", "run", "memory", "undone", "undone_worst_start", "residual", "failed",
          "ms_per_iteration")
SCORE_EVERY = 6          # time steps between scores
STEP_FIELDS = ("setting", "budget", "solver", "run", "memory", "step", "undone")


@torch.no_grad()
def rollout(start, solve, steps, carry=True, score_every=6, polish=150, field=None):
    """Simulate `steps` time steps. solve(problem, state) -> Trace. Scores are (scored steps, B).
    field(s), if given, is the electric field during time step s = 1, 2, ...

    A problem that blows up is marked failed and scores inf from then on."""
    n, state, seconds = start.n0, None, 0.0
    failed = torch.zeros(start.batch, dtype=torch.bool, device=n.device)
    undone, residual = [], []
    for s in range(1, steps + 1):
        p = Problem(n, start.kappa, start.beta, start.kind, field(s) if field else None)
        if n.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        trace = solve(p, state)
        if n.is_cuda:
            torch.cuda.synchronize()
        seconds += time.perf_counter() - t0
        state = trace.state if carry else None
        failed = failed | ~(torch.isfinite(trace.n) & (trace.n.abs() < 1e3)).all(-1).all(-1).all(-1)
        n = torch.where(failed[:, None, None, None], start.n0, trace.n)
        if s % score_every == 0:
            g_in, g_out = p.energy(p.n0), p.energy(n)
            g_best = torch.minimum(p.energy(solve_lbfgs(p, polish, n=n).n), g_out)
            drop = g_in - g_best
            u = (g_out - g_best) / drop
            u = torch.where(drop > 1e-11 * g_in.abs(), u, torch.nan)     # already relaxed: nothing to score
            undone.append(torch.where(failed, torch.inf, u))
            residual.append(torch.where(failed, torch.inf, trace.residual[-1]))
    undone, residual = (torch.stack(x) if x else None for x in (undone, residual))
    return dict(undone=undone, residual=residual, failed=failed, n=n, seconds=seconds)


@torch.no_grad()
def tune_gd_in_simulation(budget, grid, kappa, beta, kind="nematic", carry=False, starts=2, steps=36, device="cpu",
                          strength=0.0):
    """Best step and momentum over whole VALIDATION simulations. All candidates run at once, as one batch.

    Any candidate that blows up is ruled out; the rest are ranked by their mean log residual per time step."""
    grid_search = [(s, m) for s in GD_STEPS for m in GD_MOMENTA]
    one = fixed_problem("val", starts, grid, kappa, beta, kind).to(device)
    k = len(grid_search)
    start = Problem(one.n0.repeat(k, 1, 1, 1), one.kappa.repeat(k), one.beta.repeat(k), kind)
    field = None
    if strength:
        one_field = display_field("val", starts, grid, strength, dtype=one.n0.dtype, device=device)
        field = lambda s: one_field(s).repeat(k, 1, 1, 1)
    step, momentum = (torch.tensor(x, dtype=one.n0.dtype, device=device).repeat_interleave(starts)
                      for x in zip(*grid_search))
    logs = []

    def solve(p, state):
        t = solve_gd(p, budget, step, momentum, state=state)
        logs.append(t.residual[-1].clamp_min(1e-12).log())
        return t

    failed = rollout(start, solve, steps, carry=carry, score_every=steps + 1, field=field)["failed"]
    ranking = torch.where(failed, torch.inf, torch.stack(logs).nan_to_num(torch.inf).mean(0))
    best = ranking.reshape(k, starts).mean(1).argmin().item()
    return dict(zip(("step", "momentum"), grid_search[best]))


def score(run_dirs, out, settings=("k10", "k30", "k300"), budgets=(20, 60), split="test", batch=8, steps=60,
          device=None, learned_reset=False, safeguard=False, resume=False, classical=True):
    """Score every solver in simulations and write out/sim.csv, rewritten after each row. With resume, rows
    already in out/sim.csv are kept and not run again, so an interrupted scoring picks up where it stopped."""
    from .train import pick_device
    device, out = pick_device(device), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    models = {f"{Path(r).parent.name}/{Path(r).name}": load_model(Path(r) / "model.pt", device) for r in run_dirs}
    kinds = {c["config"]["kind"] for _, c in models.values()} or {"nematic"}
    if len(kinds) != 1:
        raise ValueError(f"score runs trained on one energy at a time, got {sorted(kinds)}")
    kind, rows = kinds.pop(), []
    if resume and (out / "sim.csv").exists():
        rows = read_rows([out / "sim.csv"])
        print(f"resuming: {len(rows)} rows already in {out / 'sim.csv'}", flush=True)
    done = {tuple(r[k] for k in FIELDS[:5]) for r in rows}
    if not rows or not (out / "steps.csv").exists():
        (out / "steps.csv").write_text(",".join(STEP_FIELDS) + "\n")
    for setting in settings:
        grid, kappa, beta, strength = SETTINGS[setting]
        start = fixed_problem(split, batch, grid, kappa, beta, kind).to(device)
        field = display_field(split, batch, grid, strength, dtype=start.n0.dtype, device=device) if strength else None
        for budget in budgets:
            solvers = [("L-BFGS", "-", lambda p, st: solve_lbfgs(p, budget, state=st)),
                       ("tuned GD", "-", None)] if classical else []
            solvers += [("learned", run, lambda p, st, m=m: solve_learned(p, m, budget, state=st))
                        for run, (m, _) in models.items()]
            if safeguard:
                solvers += [("safeguard", run, lambda p, st, m=m: solve_learned(p, m, budget, state=st, safeguard=True))
                            for run, (m, _) in models.items()]
            todo = [(solver, run, solve, memory) for solver, run, solve in solvers
                    for memory in (("carried", "reset") if run == "-" or learned_reset else ("carried",))
                    if (setting, budget, solver, run, memory) not in done]
            if not todo:
                print(f"{setting}, {budget} iterations per step: already done", flush=True)
                continue
            if any(solver == "tuned GD" for solver, *_ in todo):
                gd = {c: tune_gd_in_simulation(budget, grid, kappa, beta, kind, c, device=device, strength=strength)
                      for c in (True, False)}
                print(f"{setting}, {budget} iterations: tuned GD, memory carried {gd[True]}, reset {gd[False]}",
                      flush=True)
            for solver, run, solve, memory in todo:
                carry, began = memory == "carried", time.perf_counter()
                run_it = solve or (lambda p, st: solve_gd(p, budget, **gd[carry], state=st))
                r = rollout(start, run_it, steps, carry=carry, score_every=SCORE_EVERY, field=field,
                            polish=500 if strength else 150)
                per_start = torch.nan_to_num(r["undone"], nan=0.0, posinf=torch.inf).sort(0).values
                per_start = per_start[len(per_start) // 2]
                rows.append(dict(zip(FIELDS, (
                    setting, budget, solver, run, memory, r["undone"].nanmedian().item(), per_start.max().item(),
                    r["residual"].median().item(), r["failed"].double().mean().item(),
                    1000 * r["seconds"] / (steps * (budget + 1))))))
                print(f"{time.strftime('%H:%M')} {setting}, {budget} iterations, {solver} {run} {memory}: "
                      f"undone {rows[-1]['undone']:.3%}, failed {rows[-1]['failed']:.0%}, "
                      f"{time.perf_counter() - began:.0f} s", flush=True)
                with open(out / "sim.csv", "w", newline="") as f:   # rewritten as we go: safe to interrupt
                    w = csv.DictWriter(f, FIELDS)
                    w.writeheader()
                    w.writerows(rows)
                with open(out / "steps.csv", "a", newline="") as f:
                    csv.writer(f, lineterminator="\n").writerows(
                        (setting, budget, solver, run, memory, SCORE_EVERY * (i + 1), u)
                        for i, u in enumerate(r["undone"].nanmedian(1).values.tolist()))
            print(f"{setting}, {budget} iterations per step: done", flush=True)
    print_table(rows)
    return rows


def read_rows(paths):
    """Rows of finished sim.csv files, with numbers turned back into numbers."""
    rows = [r for path in paths for r in csv.DictReader(open(path))]
    for r in rows:
        r.update({k: float(r[k]) for k in FIELDS[5:]}, budget=int(r["budget"]))
    return rows


def print_table(rows):
    """Median over training seeds of each run's median share undone."""
    cells = {}
    for r in rows:
        variant = r["run"].rsplit("_s", 1)[0]
        cells.setdefault((r["setting"], r["budget"], r["solver"], variant), {}).setdefault(r["memory"], []).append(r)
    med = lambda rs, key: torch.tensor([x[key] for x in rs], dtype=torch.float64).median().item()
    print(f"\n{'setting':<8}{'iters':>5}  {'solver':<10}{'variant':<26}{'undone, carried':>16}{'undone, reset':>15}"
          f"{'residual, carried':>19}{'failed':>8}")
    for (setting, budget, solver, variant), m in cells.items():
        print(f"{setting:<8}{budget:>5}  {solver:<10}{variant:<26}{med(m['carried'], 'undone'):>16.3%}"
              f"{format(med(m['reset'], 'undone'), '.3%') if 'reset' in m else '-':>15}{med(m['carried'], 'residual'):>19.1e}"
              f"{max(x['failed'] for x in m['carried']):>8.0%}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--out", default="results/sim")
    p.add_argument("--settings", nargs="+", default=["k10", "k30", "k300"], choices=list(SETTINGS))
    p.add_argument("--budgets", nargs="+", type=int, default=[20, 60])
    p.add_argument("--split", default="test", choices=["val", "test"], help="use val while developing")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--learned-reset", action="store_true", help="also run learned solvers with memory reset")
    p.add_argument("--safeguard", action="store_true", help="also run learned solvers with the safeguard on")
    p.add_argument("--learned-only", action="store_true", help="skip L-BFGS and gradient descent, when another job runs them")
    p.add_argument("--resume", action="store_true", help="keep the rows already in OUT/sim.csv and run only the rest")
    p.add_argument("--from-csv", nargs="+", help="only print the table for finished sim.csv files")
    p.add_argument("--device")
    a = p.parse_args()
    if a.from_csv:
        return print_table(read_rows(a.from_csv))
    score(a.runs, a.out, a.settings, a.budgets, a.split, a.batch, a.steps, a.device, a.learned_reset, a.safeguard,
          a.resume, not a.learned_only)


if __name__ == "__main__":
    main()
