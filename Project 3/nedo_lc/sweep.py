"""Run the planned experiments. Finished runs are skipped, so a sweep can be restarted safely.

    python -m nedo_lc.sweep --list                         # show every run and its index
    python -m nedo_lc.sweep --experiment horizon           # run one experiment in sequence
    python -m nedo_lc.sweep --index 3                      # run a single one (SLURM array jobs)
    python -m nedo_lc.sweep --experiment nedo --jobs 6     # six runs side by side on one GPU

An experiment with `trainer: hair` trains on hair (nedo_lc/hair_train.py, configs/hair.yaml) instead.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .train import load_config, train

ROOT = Path(__file__).resolve().parent.parent


def planned_runs(experiment=None):
    plan = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text())
    if experiment and experiment not in plan:
        raise SystemExit(f"unknown experiment {experiment!r}; choose from {', '.join(plan)}")
    runs = []
    for exp, spec in plan.items():
        if experiment in (None, exp):
            trainer = {"trainer": spec["trainer"]} if "trainer" in spec else {}
            for name, settings in spec["variants"].items():
                for seed in spec["seeds"]:
                    runs.append((exp, f"{name}_s{seed}", {**trainer, **(settings or {}), "seed": seed}))
    return runs


def last_line(log):
    """The last line of a run's log. A progress line is cut down to the numbers worth watching."""
    line = (log.read_text().strip().splitlines() or ["starting"])[-1]
    if not line.startswith("step="):
        return line[:300]
    keep = ("step", "val_res@150", "val_failed", "rejected", "val_sim_undone", "val_sim_failed",
            "val_field_undone", "val_field_failed", "minutes_left")
    return " ".join(part for part in line.split() if part.split("=")[0] in keep)


def run_side_by_side(runs, a):
    """One process per run, at most a.jobs at a time. Each writes to <run>.log; progress is printed here."""
    everything = [(e, n) for e, n, _ in planned_runs()]
    waiting, active, broken = list(runs), {}, []
    env = dict(os.environ, OMP_NUM_THREADS=str(max(1, (os.cpu_count() or 1) // a.jobs)))
    printed = time.time()
    try:
        while waiting or active:
            while waiting and len(active) < a.jobs:
                exp, name, _ = waiting.pop(0)
                log = Path(a.runs_dir) / exp / f"{name}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                cmd = [sys.executable, "-u", "-m", "nedo_lc.sweep", "--index", str(everything.index((exp, name))),
                       "--runs-dir", a.runs_dir] + (["--device", a.device] if a.device else [])
                cmd += ["--set", *a.set] if a.set else []
                with open(log, "a") as f:
                    active[f"{exp}/{name}"] = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env), log
                print(f"started {exp}/{name}", flush=True)
            time.sleep(1)
            for key, (process, log) in list(active.items()):
                if process.poll() is not None:
                    del active[key]
                    broken += [key] if process.returncode else []
                    print(f"{'FAILED' if process.returncode else 'finished'} {key} (log: {log})\n      {last_line(log)}", flush=True)
            if time.time() - printed > a.report_every and active:
                printed = time.time()
                for key, (_, log) in active.items():
                    print(f"{time.strftime('%H:%M')} {key}: {last_line(log)}", flush=True)
    finally:
        for process, _ in active.values():           # stopping the sweep stops its runs
            process.terminate()
    if broken:
        raise SystemExit(f"failed: {', '.join(broken)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment")
    p.add_argument("--index", type=int)
    p.add_argument("--list", action="store_true")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--device")
    p.add_argument("--jobs", type=int, default=1, help="runs to train at the same time on one GPU")
    p.add_argument("--report-every", type=float, default=300, help="seconds between progress reports with --jobs")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override for every run, e.g. steps=500")
    a = p.parse_args()
    runs = planned_runs(a.experiment)
    if a.list:
        for i, (exp, name, settings) in enumerate(runs):
            print(f"{i:3d}  {exp}/{name}  {settings}")
        return
    if a.index is not None:
        runs = [runs[a.index]]
    if a.jobs > 1:
        return run_side_by_side(runs, a)
    for exp, name, settings in runs:
        out = Path(a.runs_dir) / exp / name
        if (out / "model.pt").exists():
            print(f"skip {out} (finished)")
            continue
        print(f"=== {out}", flush=True)
        settings = dict(settings)
        if settings.pop("trainer", None) == "hair":
            from . import hair_train
            cfg = hair_train.load_config(ROOT / "configs" / "hair.yaml", [f"{k}={v}" for k, v in settings.items()] + a.set)
            hair_train.train(cfg, out, a.device)
            continue
        cfg = load_config(ROOT / "configs" / "base.yaml", [f"{k}={v}" for k, v in settings.items()] + a.set)
        train(cfg, out, a.device)


if __name__ == "__main__":
    main()
