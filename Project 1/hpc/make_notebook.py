"""Build hpc/cifar_hpc.ipynb, the notebook that runs a queue of train.py commands in an OOD Jupyter session.

OOD only allows interactive Jupyter (no sbatch), so the notebook is the job. Edit RUNS in the generated notebook
(or here, then rebuild) to change the queue. Run: python hpc/make_notebook.py
"""
import json
import os
from pathlib import Path

cells = [
    ("markdown", """# CIFAR-10 ResNet challenge on NYU HPC (OOD Jupyter)

1. Upload `cifar_hpc_bundle.zip` to the home folder with the OOD file browser, then in a Jupyter terminal run
   `cd ~ && unzip -oq cifar_hpc_bundle.zip`. The first bundle carries the 147 MB data pack; later ones only code.
2. Start a **GPU** Jupyter session (2 to 3 hours is fine, with at least 8 CPU cores), open this notebook and use
   Run All. Idle GPU nodes are reclaimed after about 20 minutes, so start the queue straight after setup.
3. The queue is meant to span several sessions. Runs checkpoint every 2 epochs and resume from `runs/<name>/last.pt`,
   and finished runs (with `summary.json`) are skipped, so when a session ends, start a new one and Run All again.
   At most 2 epochs are lost. Each epoch line shows `eta_min`, the minutes left for that run.
4. Each finished run is packed straight away, so `~/cifar-resnet/results/` holds one `<run>.tar.gz` per finished run.
   Download the new ones (any time, even mid-queue) and unpack them locally with
   `for f in *.tar.gz; do tar -xzf "$f" -C "Project 1/runs"; done`."""),
    ("code", """import os, subprocess, sys, time, json, shutil
from pathlib import Path
PROJ = Path.home() / "cifar-resnet"
SCRATCH = Path(os.environ.get("SCRATCH", Path.home()))
ENV = SCRATCH / "cifar_env"
os.chdir(PROJ)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
assert (PROJ / "data" / "cifar_pack.npz").exists(), "data/cifar_pack.npz missing: upload the data bundle first"
"""),
    ("code", """# One-time environment on scratch (a few minutes). torch wheels bundle their own CUDA libraries.
PY = ENV / "bin" / "python"
if not PY.exists():
    subprocess.run([sys.executable, "-m", "venv", str(ENV)], check=True)
    subprocess.run([str(PY), "-m", "pip", "install", "-q", "--no-cache-dir", "torch", "torchvision", "numpy", "pandas"], check=True)
print(subprocess.run([str(PY), "-c", "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"],
                     capture_output=True, text=True))
"""),
    ("code", """# The queue: (run name, train.py arguments). Edit freely; finished runs are skipped.
# Session 1 (2026-11-01, all finished): E01, E02, E03a-c and T01; their run folders stay on the cluster and are
# skipped. Session 2 changes one thing at a time from E03a (wrn28_w58 + STRONG, 200 epochs, held-out 97.06).
STRONG = "--aug ta --cutout 0.5 --ls 0.1 --ema 0.999"
BEST = f"--arch wrn28_w58 {STRONG}"
RUNS = [
    ("E07a_wrn28w58_kdT01", f"{BEST} --epochs 200 --teacher runs/T01_wrn28_10_strong --kd 0.9 --kd-t 4"),
    ("E04_wrn28w58_sam05", f"{BEST} --epochs 200 --sam 0.05"),
    ("E05_wrn28w58_400ep", f"{BEST} --epochs 400"),
    # second teacher for E08 (ensemble distillation); over the limit on purpose, never submitted on its own
    ("T02_wrn28_10_sam05", f"--arch wrn28_10_T --epochs 200 {STRONG} --sam 0.05 --allow-over-limit --seed 1"),
    # Session 3 (from 2026-11-02). E07a's plain KD gave +0.04, so try function matching (Beyer et al. 2022): KD loss
    # only (--kd 1), T=1, teacher = T01+T02 ensemble (97.90 held-out), and mixup/CutMix inputs that the teachers also see.
    ("E07b_wrn28w58_funmatch", f"{BEST} --epochs 200 --teacher runs/T01_wrn28_10_strong runs/T02_wrn28_10_sam05 "
                               "--kd 1.0 --kd-t 1 --mix both"),
    # third teacher without label smoothing (LS teachers distill worse, Mueller et al. 2019)
    ("T03_wrn28_10_sam05_ls0", f"--arch wrn28_10_T --epochs 200 --aug ta --cutout 0.5 --ema 0.999 --sam 0.05 "
                               "--allow-over-limit --seed 2"),
    # ablation of E07b: same, without input mixing
    ("E07c_wrn28w58_funmatch_nomix", f"{BEST} --epochs 200 --teacher runs/T01_wrn28_10_strong runs/T02_wrn28_10_sam05 "
                                     "--kd 1.0 --kd-t 1"),
    # Session 4 (from 2026-11-03). E07b gained only +0.16 held-out but agrees with the teachers on 96.1% of test images
    # (E03a 94.5%), so function matching carries the teachers' behaviour onto the shifted test set. E07d measures the
    # long 3-teacher version on held-out (about 2.7 h); F02 is the same recipe on all 50k, as the final candidate.
    ("E07d_wrn28w58_fm3_600ep", f"{BEST} --epochs 600 --teacher runs/T01_wrn28_10_strong runs/T02_wrn28_10_sam05 "
                                "runs/T03_wrn28_10_sam05_ls0 --kd 1.0 --kd-t 1 --mix both"),
    # E07d reached 97.80 (+0.74 over E03a; 200 -> 600 epochs added about +0.5), so first try twice as long on held-out
    # (about 5.3 h, two sessions). F02 follows only if there is time; E07d/E07e are valid finals on their own.
    ("E07e_wrn28w58_fm3_1200ep", f"{BEST} --epochs 1200 --teacher runs/T01_wrn28_10_strong runs/T02_wrn28_10_sam05 "
                                 "runs/T03_wrn28_10_sam05_ls0 --kd 1.0 --kd-t 1 --mix both"),
    # Session 6 (from 2026-11-04). E07e (1200 epochs) gave 97.70, so the student is saturated: 83 of E07d's 110
    # held-out errors are also teacher errors, and the teachers disagree much more on the test images (95.2-95.5%)
    # than on held-out (98.4%). So add a fourth teacher with T03's recipe (~73 min) and distill from all four (~3.2 h).
    # E07f runs only if the four-teacher ensemble beats the three-teacher one on held-out (GATES below).
    ("T04_wrn28_10_sam05_ls0_s3", f"--arch wrn28_10_T --epochs 200 --aug ta --cutout 0.5 --ema 0.999 --sam 0.05 "
                                  "--allow-over-limit --seed 3"),
    ("E07f_wrn28w58_fm4_600ep", f"{BEST} --epochs 600 --teacher runs/T01_wrn28_10_strong runs/T02_wrn28_10_sam05 "
                                "runs/T03_wrn28_10_sam05_ls0 runs/T04_wrn28_10_sam05_ls0_s3 --kd 1.0 --kd-t 1 --mix both"),
    ("F02_wrn28w58_fm3_600ep_full", f"{BEST} --epochs 600 --val 0 --teacher runs/T01_wrn28_10_strong "
                                    "runs/T02_wrn28_10_sam05 runs/T03_wrn28_10_sam05_ls0 --kd 1.0 --kd-t 1 --mix both"),
    # Open for teammates (strategies.md): a teacher with a different architecture for variety (about 40 min on an A100).
    # Build a bundle with only this run: ONLY_RUNS=T05_wrn16_8_sam05_ls0 bash hpc/make_bundle.sh --data
    ("T05_wrn16_8_sam05_ls0", "--arch wrn16_8_T --epochs 200 --aug ta --cutout 0.5 --ema 0.999 --sam 0.05 "
                              "--allow-over-limit --seed 4"),
]
ONLY = None  # replaced at build time by ONLY_RUNS (space-separated run names); None keeps the whole queue
if ONLY:
    RUNS = [r for r in RUNS if r[0] in ONLY]
WORKERS = min(8, os.cpu_count() or 1)
TEACHERS3 = ["runs/T01_wrn28_10_strong", "runs/T02_wrn28_10_sam05", "runs/T03_wrn28_10_sam05_ls0"]
# A gated run starts only if its check passes; the check runs when the queue reaches it.
GATES = {"E07f_wrn28w58_fm4_600ep": (TEACHERS3, TEACHERS3 + ["runs/T04_wrn28_10_sam05_ls0_s3"])}
"""),
    ("code", """def run(name, args):
    out = PROJ / "runs" / name
    if (out / "summary.json").exists():
        print("skip", name); return
    if name in GATES and not gate_passes(*GATES[name]):
        print("gate failed, skip", name); return
    out.mkdir(parents=True, exist_ok=True)
    cmd = f"{PY} src/train.py {args} --workers {WORKERS} --out runs/{name}"
    print(">>", cmd, flush=True)
    with open(out / "stdout.log", "a") as log:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            log.write(line); log.flush()
            if line.startswith(("{", "SUMMARY", "resumed", "Traceback")) or "Error" in line:
                print(line, end="", flush=True)
        p.wait()
    if p.returncode:
        print(f"{name} failed with code {p.returncode}; see {out / 'stdout.log'}")
    else:
        pack(name)

def gate_passes(old, new):
    # The new teacher set must beat the old one on held-out (softmax average of the saved logits)
    accs = []
    for runs in (old, new):
        r = subprocess.run([str(PY), "src/compare.py", *runs, "--ensemble"], capture_output=True, text=True)
        if r.returncode:
            print(r.stderr); return False
        accs.append(float(r.stdout.split()[-1]))
    print(f"gate: {len(old)} teachers {accs[0]:.4f}, {len(new)} teachers {accs[1]:.4f}", flush=True)
    return accs[1] > accs[0]

def pack(name):
    # One small archive per finished run (no last.pt), ready for the OOD file browser
    (PROJ / "results").mkdir(exist_ok=True)
    subprocess.run(["tar", "czf", f"results/{name}.tar.gz", "--exclude=last.pt", "-C", "runs", name], check=True)
    print(f"packed ~/cifar-resnet/results/{name}.tar.gz", flush=True)

for name in [n for n, _ in RUNS if (PROJ / "runs" / n / "summary.json").exists()]:
    if not (PROJ / "results" / f"{name}.tar.gz").exists():
        pack(name)
print("to do:", [n for n, _ in RUNS if not (PROJ / "runs" / n / "summary.json").exists()])
for name, args in RUNS:
    run(name, args)
"""),
]

only = os.environ.get("ONLY_RUNS", "").split()
if only:
    cells = [(t, s.replace("ONLY = None", f"ONLY = {only!r}")) for t, s in cells]

nb = {
    "cells": [
        {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
         **({"outputs": [], "execution_count": None} if t == "code" else {})}
        for t, s in cells
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "nbformat": 4, "nbformat_minor": 5,
}
out = Path(__file__).with_name("cifar_hpc.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
