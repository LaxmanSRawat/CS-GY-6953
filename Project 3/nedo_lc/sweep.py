"""Run the planned experiments. Finished runs are skipped, so a sweep can be restarted safely.

    python -m nedo_lc.sweep --list                         # show every run and its index
    python -m nedo_lc.sweep --experiment horizon           # run one experiment in sequence
    python -m nedo_lc.sweep --index 3                      # run a single one (SLURM array jobs)
"""
import argparse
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
            for name, settings in spec["variants"].items():
                for seed in spec["seeds"]:
                    runs.append((exp, f"{name}_s{seed}", {**(settings or {}), "seed": seed}))
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment")
    p.add_argument("--index", type=int)
    p.add_argument("--list", action="store_true")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--device")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override for every run, e.g. steps=500")
    a = p.parse_args()
    runs = planned_runs(a.experiment)
    if a.list:
        for i, (exp, name, settings) in enumerate(runs):
            print(f"{i:3d}  {exp}/{name}  {settings}")
        return
    if a.index is not None:
        runs = [runs[a.index]]
    for exp, name, settings in runs:
        out = Path(a.runs_dir) / exp / name
        if (out / "model.pt").exists():
            print(f"skip {out} (finished)")
            continue
        print(f"=== {out}", flush=True)
        cfg = load_config(ROOT / "configs" / "base.yaml", [f"{k}={v}" for k, v in settings.items()] + a.set)
        train(cfg, out, a.device)


if __name__ == "__main__":
    main()
