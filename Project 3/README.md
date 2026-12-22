# Learned Optimizer for Liquid Crystals

CS-GY 6953 Project 3. We apply the training recipe of [NeDO](https://github.com/zhojyu/nedo), a neural solver for cloth, to nematic liquid crystals, and study what makes the learned solver fast and stable. See [proposal.md](proposal.md) for the research question and experiment plan.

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
python -m nedo_lc.rollout --runs runs/nedo/* --out results/sim --settings k10 k30 k300
python -m nedo_lc.rollout --runs runs/nedo/nedo_full_* --out results/sim_field --settings f10 f30 --safeguard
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

## Hair: the same recipe on new physics

`nedo_lc/hair.py` puts 32 hair strands of 32 nodes on a moving head, stored as the same 32x32 grid, so the network and every solver run unchanged. Each time step is one backward-Euler step with momentum, stretching, bending, gravity, a spherical head and a push-apart between neighbouring strands; twisting is not modelled. Training follows NeDO's episodes, as in S01, either from scratch or fine-tuned from NeDO's cloth weights or one of our crystal models.

```bash
python -m nedo_lc.sweep --experiment hair --jobs 9                     # 9 runs: scratch, ft_cloth, ft_lc x 3 seeds
python -m nedo_lc.hair_train --config configs/hair.yaml --out runs/hair/x_s0 --set init_from=cloth   # one run
python -m nedo_lc.hair_eval bench --runs runs/hair/* --out results/hair/bench --settings main soft stiff_x10 long dense --fixes
python -m nedo_lc.hair_eval sim --runs runs/hair/* --out results/hair/sim_h300 --settings h300 --safeguard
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

Training runs at about 72 ms per step on a 2-core CPU, or roughly 10 minutes for one 8,000-step run. On a Colab L4 it takes 15 ms per step, or 2 minutes per run.

## Credits

- The network is adapted from NeDO by Zhou et al. (Apache License 2.0, copy in `LICENSE-NeDO`, [source](https://github.com/zhojyu/nedo)). `nedo_lc/model.py` was rewritten for regular grids, with options for history length and step-size mode. The energy, solvers, training loop and experiments are new.
- An AI assistant (Claude) helped write the initial code and proposal. The team reviewed and is responsible for it.
