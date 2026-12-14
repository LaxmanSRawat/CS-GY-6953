"""How well the runs of one pack shared the GPU, and what each run produced.

    python hpc/report_gpu.py hpc/logs/gpu-<job>.csv [run id ...]      (from the Project 2 folder)

Prints the GPU utilisation and memory from the nvidia-smi samples, then one line per run: training minutes,
steps, the first and last reward, and validation accuracy (overall and per difficulty) from its summary files.
"""
import json
import statistics
import sys
from pathlib import Path


def gpu_line(csv):
    util, mem = [], []
    for line in csv.read_text().splitlines():
        f = [x.strip() for x in line.split(",")]
        try:
            util.append(float(f[1]))
            mem.append(float(f[3]) / 1024)
        except (IndexError, ValueError):
            continue
    if not util:
        return "GPU: no nvidia-smi samples"
    busy = sum(u > 0 for u in util) / len(util)
    return (f"GPU: {len(util)} samples (every 5 s, {len(util) * 5 / 60:.0f} min), utilisation mean "
            f"{statistics.mean(util):.0f}% median {statistics.median(util):.0f}%, busy in {100 * busy:.0f}% "
            f"of samples, memory peak {max(mem):.1f} GB")


def run_line(run):
    s = run / "summary.json"
    v = next(iter(sorted(run.glob("validation*_summary.json"))), None)
    if s.exists():
        d = json.loads(s.read_text())
        return (f"{run.name:>20}: train {d['train_minutes']:5.1f} min ({d['parallel_lanes']} lanes), {d['steps']} steps, "
                f"reward {d['reward_first10pct']} -> {d['reward_last10pct']}, val {d['val_accuracy']:.3f} "
                f"(E {d['val_acc_easy']:.2f} M {d['val_acc_medium']:.2f} H {d['val_acc_hard']:.2f}), "
                f"format {d['val_format_ok']:.2f}")
    if v:
        d = json.loads(v.read_text())
        return (f"{run.name:>20}: eval {d['seconds']:.0f} s, val {d['accuracy']:.3f} (E {d['acc_easy']:.2f} "
                f"M {d['acc_medium']:.2f} H {d['acc_hard']:.2f}), format {d['format_ok']:.2f}, "
                f"lenient {d['acc_lenient_parser']:.3f}")
    return f"{run.name:>20}: no summary (unfinished or failed)"


def main():
    csv = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    print(gpu_line(csv) if csv and csv.exists() else "GPU: no nvidia-smi samples")
    names = sys.argv[2:] or sorted(p.name for p in Path("runs").iterdir() if p.is_dir() and not p.name.startswith("_"))
    for name in names:
        print(run_line(Path("runs") / name))


if __name__ == "__main__":
    main()
