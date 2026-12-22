# One Learned Optimizer, Two Materials: Liquid Crystals and Hair

CS-GY 6953 Deep Learning, Project 3, Fall 2026. Laxman Singh Rawat, Yathin Reddy Duvuru and Roshi Bhati.

Physics simulations search for the state with the lowest energy at every time step. [NeDO](https://github.com/zhojyu/nedo) trains a small neural network (113,574 parameters) to do this search for cloth, using only the energy itself and no example solutions. We apply its training recipe to a liquid crystal and to hair, study which parts of it matter, and find out when the learned solver beats classical ones.

**[Report (PDF)](report/report.pdf)** | **Videos:** [liquid crystal](https://youtu.be/_9vxI3C2Nf8), [hair](https://youtu.be/qmIDLg-r-1E) | [Original proposal](proposal.md) | [All experiments, with targets and verdicts](strategies.md)

## Main results

Share of each time step's work left undone with 20 iterations per time step (lower is better; median over 8 test simulations, and the range over 3 trainings for the learned solver):

| System | L-BFGS | Tuned gradient descent | Learned solver |
|---|---|---|---|
| Liquid crystal, switching field, stiffness 30 | 18.2% | 26.0% | **6.8%** (6.2 to 8.1) |
| Hair on a moving head, stiffness 300 | 4.7% | 19.0% | **1.9%** (1.8 to 2.0) |

- The learned solver leads when iterations are few and the material keeps moving. L-BFGS wins once the crystal settles, or when many iterations are allowed.
- The network needs its memory and an adjustable step size, and training on whole simulations improves it most.
- It can blow up in situations unlike its training. Training with switching fields, or a safety check at run time, repairs this on the crystal.

## Setup

Python 3.10 or newer and PyTorch 2.9 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # about 30 seconds on a laptop CPU
```

Run every command from this folder. A GPU is used automatically if there is one; add `--device cpu` to avoid it.

## Quick check

Trains a small version, then scores it:

```bash
python -m nedo_lc.train --config configs/base.yaml --out runs/quick/quick_s0 --set steps=1000 val_every=250
python -m nedo_lc.evaluate --runs runs/quick/quick_s0 --out results/quick --batch 4
```

## Reproducing the experiments

There are 54 training runs: the 33 below, 12 that follow NeDO's own training (next section) and 9 on hair. Finished runs are skipped, so any command can be restarted.

```bash
python -m nedo_lc.sweep --list                     # see all runs
python -m nedo_lc.sweep --experiment main          # 3 seeds of the base model
python -m nedo_lc.sweep --experiment horizon       # A: training solve length
python -m nedo_lc.sweep --experiment ablation      # B: history and step size
python -m nedo_lc.sweep --experiment optimizer     # C: Muon against AdamW
python -m nedo_lc.sweep --experiment energy        # control: arrow energy
```

Then evaluate and plot:

```bash
# A, B and C: compare trained variants (repeat with runs/ablation/* and runs/optimizer/*)
python -m nedo_lc.evaluate --runs runs/main/* runs/horizon/* --out results/horizon
python -m nedo_lc.plots convergence --results results/horizon --out results/horizon/convergence.png
python -m nedo_lc.plots training --runs runs/main/* runs/horizon/* --out results/horizon/training.png

# D: stability fixes.  E: outside the training range
python -m nedo_lc.evaluate --runs runs/main/* --out results/fixes --fixes
python -m nedo_lc.evaluate --runs runs/main/* --out results/limits --settings main soft stiff_x10 order_x10 grid64 grid128

# Microscope-style pictures, learned solver against L-BFGS
python -m nedo_lc.plots texture --run runs/main/base_s0 --out results/texture.png
```

### NeDO's training recipe, scored inside simulations

These runs train on short simulations instead of single solves. The 500,000-step runs need a GPU (about 2.75 hours for three side by side on a Colab L4; sections 8 and 9 of the notebook).

```bash
python -m nedo_lc.sweep --experiment episodes --jobs 3     # S01a: short simulations, 8,000 steps
python -m nedo_lc.sweep --experiment nedo --jobs 6         # S01b: NeDO's full recipe against single solves
python -m nedo_lc.sweep --experiment field --jobs 3        # S02b: with a switching electric field

# 8 test simulations, 64x64 grid, 60 time steps. k = no field, f = switching field, then the stiffness
python -m nedo_lc.rollout --runs runs/nedo/*_s? --out results/sim --settings k10 k30 k300
python -m nedo_lc.rollout --runs runs/nedo/nedo_full_s? --out results/sim_field --settings f10 f30 --safeguard
```

### Simulation videos

`results/videos/` compares every solver side by side in a time-stepping simulation (96x96 grid, 120 time steps). Each solver gets the same number of iterations per step and carries its own state forward. The score is the share of each step's possible energy drop left undone, measured against an L-BFGS polish of that solver's own result, so it does not depend on the path a solver took.

```bash
git clone --depth 1 https://github.com/zhojyu/nedo external/nedo     # for the cloth-model panel
python -m nedo_lc.video simulate --out results/videos/sims/main60.pt --budget 60   # about 20 min on 2 CPU cores
python -m nedo_lc.video render --sim results/videos/sims/main60.pt --out results/videos/solvers_60_iterations.mp4
```

The other two videos use `--budget 20`, and `--budget 60 --kappa 300`. The simulation files are about 75 MB each and are not committed. By default the learned solvers start every time step with fresh memory; `--carry-memory` keeps their memory (past gradients, past updates and step size) from one time step to the next, as NeDO does. `--device cuda` runs the simulation on a GPU.

**Colab:** open [`notebooks/colab.ipynb`](https://colab.research.google.com/github/LaxmanSRawat/CS-GY-6953/blob/project3/Project%203/notebooks/colab.ipynb) (it clones the `project3` branch). It measures training speed by batch size, times the solvers on the GPU, runs the memory-carried videos and can retrain any experiment, saving to `MyDrive/nedo_lc`. **NYU Torch:** edit the account in `slurm/sweep.sbatch`, then submit it.

### Optional: start from NeDO's cloth weights

```bash
git clone --depth 1 https://github.com/zhojyu/nedo external/nedo
python -m nedo_lc.train --config configs/base.yaml --out runs/transfer/cloth_s0 \
    --set init_from=external/nedo/checkpoints/2026-12-05.pt
```

## Which files and commands give each result in the report

The scores are committed, so every number can be checked without running anything. The commands recompute them from the committed models in `runs/`. Use a new `--out` folder to keep the committed scores. The simulation scores take minutes on a GPU and up to hours on a CPU.

| Report | Saved scores | Command |
|---|---|---|
| Table 2, crystal with a field; Table 5 | `results/field_s02b/` | (a) |
| Table 2, crystal without a field; Table 4 | `results/gpu/sim_k10`, `sim_k30`, `sim_k300` | (b) |
| Table 2, hair | `results/hair/sim_h300`, `sim_h1000` | (c) |
| Table 3 | `results/{horizon,ablation,optimizer}` (CPU), `results/gpu/` (same names, GPU) | "Reproducing the experiments", above |
| Table 6 | `results/field_high/` (20 iterations), `results/field_high_long/` (60 and 150) | (d) |
| Figure 3 | `results/steps/` | (e) |
| Figure 4 | `results/gpu/s01_benchmark/`, `results/hair/bench/` | (f) |
| Figure 5 | `runs/hair/*/log.jsonl` | training, next section |
| Section 5.2, hand-over to L-BFGS | `results/gpu/fixes/` | `evaluate --fixes`, above |
| Section 5.3, keeping the memory between time steps | `results/memory_check/results.jsonl` | (g) |
| Section 5.4, networks never trained on hair; both videos | the videos | "Report and its videos", below |
| Section 6, failures with a field before any retraining | `results/field/`, `results/field_safeguard/` | (a) with only `runs/nedo/nedo_full_s?` |
| Section 6, time per iteration | `results/gpu/gpu_timing/` | (h) |

```bash
# (a) switching field: NeDO's recipe, trained with and without fields, with and without the safety check
python -m nedo_lc.rollout --runs runs/nedo/nedo_full_s? runs/field/nedo_field_s? --out results/new/field --settings f10 f30 k10 k30 --safeguard
# (b) no field: single problems against simulations, short against long training
python -m nedo_lc.rollout --runs runs/gpu/main/* runs/episodes/timestep_s? runs/nedo/*_s? --out results/new/sim --settings k10 k30 k300
# (c) hair at both stiffnesses
python -m nedo_lc.hair_eval sim --runs runs/hair/*_s? --out results/new/hair --settings h300 h1000 --budgets 20 60 --safeguard
# (d) crystal at high stiffness
python -m nedo_lc.rollout --runs runs/nedo/nedo_full_s? --out results/new/high --settings f100 f300 --budgets 20 60 150 --safeguard
# (e) score at each time step (steps.csv)
python -m nedo_lc.rollout --runs runs/nedo/nedo_full_s? runs/field/nedo_field_s? --out results/new/steps --settings k30 f30 --budgets 20
# (f) single problems up to 500 iterations
python -m nedo_lc.evaluate --runs runs/gpu/main/* runs/nedo/*_s? --out results/new/bench --settings main grid64
python -m nedo_lc.hair_eval bench --runs runs/hair/*_s? --out results/new/hair_bench --settings main
# (g) memory cleared (0) or kept (1) between time steps: stiffness, iterations, run, 0 or 1
python results/memory_check/check.py 10 20 main/base_s0 0
python results/memory_check/check.py 10 20 main/base_s0 1
# (h) milliseconds per iteration, on a GPU
python -m nedo_lc.evaluate --runs runs/main/base_s0 --out results/new/timing --settings main grid64
```

In the result files, settings `k` are the crystal without a field, `f` with a switching field and `h` hair, followed by the stiffness. `nedo_full` is NeDO's full recipe, `nedo_field` the same with switching fields, `single_long` equally long training on single problems, `safeguard` the safety check, and `undone` the share of a time step's work left undone.

## Hair: the same recipe on new physics

`nedo_lc/hair.py` puts 32 hair strands of 32 nodes on a moving head, stored as the same 32x32 grid, so the network and every solver run unchanged. Each time step is one backward-Euler step with momentum, stretching, bending, gravity, a spherical head and a push-apart between neighbouring strands; twisting is not modelled. Training follows NeDO's episodes, as in S01, either from scratch or fine-tuned from NeDO's cloth weights or one of our crystal models.

```bash
python -m nedo_lc.sweep --experiment hair --jobs 9                     # 9 runs: scratch, ft_cloth, ft_lc x 3 seeds
python -m nedo_lc.hair_train --config configs/hair.yaml --out runs/hair/x_s0 --set init_from=cloth   # one run
python -m nedo_lc.hair_eval bench --runs runs/hair/*_s? --out results/hair/bench --settings main soft stiff_x10 long dense --fixes
python -m nedo_lc.hair_eval sim --runs runs/hair/*_s? --out results/hair/sim_h300 --settings h300 --safeguard
python -m nedo_lc.hair_eval sim --runs runs/hair/*_s0 --out results/hair/video --settings h300 --budgets 20 \
    --steps 240 --batch 2 --save-trajectory                            # positions for the video
```

`ft_cloth` needs `external/nedo` (see above). On NYU HPC: `bash hpc/make_bundle.sh` on the Mac, then follow the steps at the top of `hpc/submit.sh` (`setup`, `check`, `run`, `status`, `results`). One 40,000-step run takes about 20 minutes on a Mac CPU (31 ms per step).

## Pilot results

`results/pilot` and `runs/pilot` hold three single-seed models trained while writing the proposal: AdamW for 4,000 steps, and Muon for 4,000 and 12,000. Regenerate the scores with:

```bash
python -m nedo_lc.evaluate --runs runs/pilot/* --out results/pilot --fixes
```

## Report and its videos

```bash
for s in lbfgs gd field nofield nofield_safe; do python -m nedo_lc.report_video simulate crystal --solver $s; done
for s in lbfgs gd scratch cloth_untrained crystal_untrained; do python -m nedo_lc.report_video simulate hair --solver $s; done
python -m nedo_lc.report_video check crystal              # compare with the published scores (also: hair)
python -m nedo_lc.report_video render crystal             # results/videos/report_crystal.mp4 (also: hair)
python report/make_report_figures.py                      # figures, then: cd report && tectonic report.tex
```

`cloth_untrained` needs `external/nedo` (see above).

## What is where

| File | Contents |
|---|---|
| `nedo_lc/problem.py` | The liquid crystal energy and problem generator |
| `nedo_lc/model.py` | The network |
| `nedo_lc/solvers.py` | Gradient descent, L-BFGS, learned solver, cap, safeguard, hybrid |
| `nedo_lc/train.py` | Self-supervised training |
| `nedo_lc/evaluate.py` | Test-set scoring and baseline tuning |
| `nedo_lc/rollout.py` | Scoring inside simulations, with or without the switching field |
| `nedo_lc/sweep.py`, `configs/experiments.yaml` | The planned runs |
| `nedo_lc/plots.py` | Figures |
| `nedo_lc/video.py`, `nedo_lc/video_render.py` | Simulation videos |
| `nedo_lc/hair.py`, `hair_train.py`, `hair_eval.py` | Hair: physics, training, scoring |
| `hpc/` | NYU HPC scripts for the hair runs |
| `tests/` | Checks of the physics, solvers and training |

Each run folder holds `config.yaml`, `log.jsonl` (validation during training) and `model.pt`. Each results folder holds `results.csv` and `curves.pt`.

## Method in brief

- **Data:** generated on the fly from random orientations. No dataset is needed. Training, validation and test use separate random seeds.
- **Training:** 8 problems are solved in parallel. After each network update, the loss is the new energy, and gradients flow through that one update only. Each problem is replaced after 10 to `horizon_max` iterations.
- **Model kept:** always the final one, never the best on validation.
- **Cost unit:** one iteration is one energy-and-gradient evaluation, for every solver.
- **Two quality measures:** relative gradient norm (did it converge?) and energy gap against L-BFGS (did it find a good minimum?). Different solvers can settle into different defect patterns.
- **Baselines:** gradient descent is re-tuned on validation problems for every setting and budget. The learned solver gets no such tuning.

Hyperparameters are in `configs/base.yaml`.

## Compute

Training runs at about 72 ms per step on a 2-core CPU, or roughly 10 minutes for one 8,000-step run. On a Colab L4 (GPU) it takes 15 ms per step, or 2 minutes per run. The 500,000-step crystal runs took about 2.75 hours for three side by side on the L4, and the nine 40,000-step hair runs about 45 minutes side by side on an A100 (NYU HPC).

## Credits

- The network is adapted from NeDO by Zhou et al. (Apache License 2.0, copy in `LICENSE-NeDO`, [source](https://github.com/zhojyu/nedo)). `nedo_lc/model.py` was rewritten for regular grids, with options for history length and step-size mode. The energies, solvers, training loop and experiments were written for this project, with the training loop following NeDO's code. The hair runs `ft_cloth` start from NeDO's released cloth weights.
- We used Anthropic's Claude (Claude Code) to write and test most of the code under our direction, to check results against each other, to draw the figures and videos, and to draft the proposal and the report. We chose the questions and experiments, reviewed the output, and are responsible for it.
