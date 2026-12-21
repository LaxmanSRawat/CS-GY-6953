# Session history

The running log of Project 3. Each session appends what was done, what worked, what didn't and by how much. Detailed scores live in `strategies.md`.

## Session 1, 2026-12-15 to 16 (Laxman with Claude): scoping, pilot and code

**Topic.** Started from NeDO (Zhou et al., 2026), a 113,574-parameter learned optimizer trained self-supervised on cloth. Smoke had already been shown as a 400-step fine-tune, so we picked nematic liquid crystals (an orientation field, also a 3D vector per node) as new physics. Metamizer (Wandel et al., ICLR 2025) is the closest prior work. Noted that NeDO's paper uses 3 past gradients and updates but the released code uses 1.

**Transfer probe (polar energy, CPU).** The released cloth checkpoint diverged zero-shot. Fine-tuned for 400 steps it was about 4x better at 60 iterations than a model trained from scratch for 400 steps. Trained from scratch for 10,000 steps it was about 17x better than classical solvers at 30 iterations but blew up after about 150; with properly tuned baselines the gain was nearer 6x. Decision: train from scratch, compare against the cloth weights only as an extra.

**Proposal and code.** Wrote `proposal.md` (research question: what makes the learned solver fast and stable; experiments A horizon, B ablation, C optimizer, D stability fixes, E limits). Switched to the head-tail symmetric nematic energy. Built `nedo_lc/` (energy, network compatible with NeDO's weights, GD/L-BFGS baselines, safeguard, step cap, hybrid, training, evaluation, plots, sweep), 24 tests, a Colab notebook (run end to end in quick mode, which caught a plotting bug) and a SLURM array script.

**Pilot (1 seed each, `runs/pilot`).** Muon 4k: 6.7e-3 @60 and 3.8e-4 @150 against ~1.1e-2 and 2.4e-3 for the best classical. AdamW 4k lost to gradient descent. Muon 12k was no better than 4k, so the base uses 8,000 steps. Found that L-BFGS and the learned solver settle into different defect patterns, so added the energy-gap measure.

**Problems.** Two background jobs on 2 cores slowed each other badly; ran them one at a time. On CPU a learned iteration cost about 40 ms against 2 to 5 ms for the classical solvers.

**Git.** Claude committed Project 3 on a `project3` branch but the push was refused (no GitHub App access); Laxman pushed it (commit 5384afe5, 2026-12-17).

## Session 2, 2026-12-17 to 18 (Yathin): full sweep and evaluation

- Ran all 33 training runs. The main and horizon runs took about 6 minutes each (machine to confirm); optimizer, ablation and energy runs ran on a 2-vCPU, 11 GB VPS through `slurm/vps_queue.sh` at about 28 minutes each (`logs/vps_queue.log`). The VPS log shows a harmless `mkldnn_matmul` bf16 warning from Muon on that CPU.
- Evaluated every experiment on CPU (`results/<experiment>/`, tables in `results/logs/`). Commits d80d194e and edc34e07 on `project3`.
- Results (details in `strategies.md`): base beats both baselines at 60 to 150 iterations with 0 failures; H1, H3 and H4 supported, H2 partly; AdamW at lr 1e-3 blew up in 2 of 3 seeds; 3-step memory and per-node step size ~3x better at 500; the advantage disappears at 10x stiffness and on larger grids after about 60 iterations.

## Session 3, 2026-12-19 to 20 (Laxman with Claude): results summary, simulation videos, context files

**Summary.** Read Yathin's results from the `project3` branch and summarised them (see `strategies.md`). The code had not changed apart from the queue script.

**Videos.** Added `nedo_lc/video.py` and `nedo_lc/video_render.py` and made three 18-second videos in `results/videos/` (96x96 grid, 120 time steps, same random start, seed-0 models): 60 iterations per step at stiffness 10, 20 iterations per step, and 60 at stiffness 300. Each has eight panels (converged L-BFGS reference, gradient descent, L-BFGS, NeDO cloth weights, base, 3-step memory, no memory, AdamW) and a chart of each step's share left undone.

**Measure changed mid-way.** First tried energy relative to the reference trajectory; it was misleading because solvers take different paths (defects merge at different times), so gradient descent looked "0.5x reference" by luck. Replaced it with a path-independent per-step score: L-BFGS polishes the solver's own result for 150 iterations, and the score is the share of that step's possible energy drop left undone.

**Finding.** Inside a simulation L-BFGS wins: at 60 iterations per step the base model leaves 46% of each step undone (GD 2%, 3-step memory 0.00%, L-BFGS 0.00%); at 20 iterations or 10x stiffer, every learned model is near no progress. Likely cause: training only ever starts from random noise, while later simulation steps start from smooth states. The cloth weights blow up in all three videos. Each video is a single run, so the report should back claims with the multi-seed results.

**NeDO comparison (2026-12-20).** Read NeDO's training code (`nedo/train/pool.py`, `train.yaml`, `nedo/solver/solver.py`). NeDO trains on short simulations: 1 to 128 time steps per episode (longer ones unlocked every 5,000 training steps), 10, 20 or 30 iterations per time step, each time step starting from the network's own result, and the network's memory (including its step size) kept across time steps. We trained on single solves from random noise and reset the memory at every time step, also in the videos. The loss is the same. This likely explains the simulation gap, and means we have not yet reproduced NeDO's recipe. Planned M01 (carry memory in the videos, no retraining), G01 (Colab GPU) and S01 (NeDO-style training across time steps); details and bars in `CLAUDE.md` and `strategies.md`. Laxman will do them in Claude Code. Also checked GPU readiness: training and evaluation already use CUDA; the video script and the notebook's clone step still need changes.

**Git and context.** Wrote this file, `strategies.md` and `CLAUDE.md` for Project 3, and marked Project 3 active in the root `CLAUDE.md`. None of it, nor the videos and video code, is committed yet.

**Open.** M01, G01, S01 and T01 (in that order), then the report (due 2026-12-22 23:59 ET); merge `project3` into `main`; commit the videos, video code and context files.

## Session 4, 2026-12-21 (Yathin with Claude): S02a on the switching display

Laxman's S01 work and the Colab runs (session 4 in `CLAUDE.md`) are not logged in this file yet.

**Setup.** Rebased onto Laxman's `project3` (a9e4c213). Ran S02a on Yathin's Mac (CPU, one job at a time, about 35 minutes each) with `rollout.py`: `nedo_full`, `single_long` and the GPU `base` (3 seeds each) against tuned GD and L-BFGS, 8 test simulations, 64x64, 60 steps, field strength 0.05, 20 iterations per step, memory carried. Laxman ran the same scoring on his Mac at the same time and pushed it, so my numbers are a rerun; the two agree closely (for example the safeguard at stiffness 10: 0.13 / 0.086 / 0.15% against his 0.13 / 0.07 / 0.13%).

**Results.** Tables and verdicts are in `strategies.md` (S02a plain, S02a safeguard, S02a-high). `nedo_full` leaves 0.06-0.09% undone at stiffness 10 against 1.8% for the better L-BFGS, and 7.3-10.9% at stiffness 30 against 18.8%, but 38% and 12% of simulations fail in seeds 0 and 1 at stiffness 30. The safeguard removes every failure (9.7-11.4% at stiffness 30; 0.09-0.15% at 10) but seed 2 at stiffness 30 is then behind `single_long` (11.4% against 9.6%). Bars: (1) no failures missed without the safeguard, (2) beats L-BFGS met, (3) beats `single_long` and `base` met without the safeguard.

**Higher stiffness.** Added `f100` and `f300` to `SETTINGS`. A 500-iteration polish matches a 3000-iteration one to about 2e-12 of the energy drop at stiffness 30, 100 and 300 on 2 problems. With the safeguard, `nedo_full` leaves 41-46% (stiffness 100) and 53-57% (300) undone against 53% and 61% for the better L-BFGS, with no failures; plain, it fails in 88% and 25% of simulations in two seeds at stiffness 100 and 62% in one seed at 300. Every solver leaves 40-60% undone at 20 iterations.

**Problems.** The first `pkill` of a plain-only run also killed a waiting shell whose command line matched; the plain run was aborted after 2 rows and kept as `results/field_high_plain_aborted/`. A later run at 60 and 150 iterations (S02c) was stopped when the session ended and wrote nothing.

**Decisions.** After rebasing, Laxman's own S02a rows and the S02b training were already on the branch, so my rows are marked as a rerun (S02a-rep). The safeguard alone removes the failures, and the failure pattern looks like instability, not missing field knowledge, but this is a guess and was not tested.

**Open.** S02b results (Laxman's retraining on Colab); S02c (60 and 150 iterations, `f100 f300`, safeguard); R01 report figures; the report (due 2026-12-22 23:59 ET); merge `project3` into `main`.
