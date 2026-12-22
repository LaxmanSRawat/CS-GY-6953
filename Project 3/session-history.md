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

## Session 5, 2026-12-21 to 22 (Roshi with Claude): hair, new physics with the same recipe

**Brief from Laxman.** The same approach on a different physics problem, hair: the same recipe, trained from scratch **and** fine-tuned, both compared with the classical solvers; as much of the hair physics as possible (bending, twisting, gravity, collisions); the model trained on hair; a video. Compute: NYU HPC. Code and documents kept in the existing style.

**Physics (`nedo_lc/hair.py`).** 32 strands of 32 nodes stored as the same 32x32 grid of 3-vectors (rows are neighbouring strands on the scalp), so the network, every solver and the cloth weights work unchanged. One backward-Euler step: momentum, stretching, bending with clamped roots, gravity, a spherical head and a push-apart between neighbouring strands; roots pinned to a head that turns, nods and sways, so the hair keeps being pushed, as NeDO's cloth is (the gap `CLAUDE.md` notes for the crystal). Left out: **twisting** (needs a twist angle per edge, which a grid of 3-vectors cannot hold), curls, strand-strand contact beyond neighbours. Checks: gradient against finite differences, pinned roots, hair stays outside the head.

**Measure changed before any training.** Tuned GD picked the largest step of its grid, so the step unit (`lipschitz()`) was too cautious and would have been unfair to GD. Measured the true curvature by power iteration and tightened the bound. The crystal's energy gap divides by the L-BFGS energy, which is negative for hair (gravity), so hair's gap is the share of the possible energy drop left.

**Pilots (Mac CPU, seed 0, validation problems; `strategies.md` HAIR-P0 to P2).** Stiffness 300 is about as hard as the crystal's main setting. From scratch, NeDO's episodes learn (8.6e-3 @60 at 4,000 steps, level with L-BFGS). Fine-tuning for 1,000 steps from cloth or from the crystal's `nedo_full_s0` beats scratch at 4,000. The cloth weights blow up before training, as on the crystal; the crystal model already works on hair before any training.

**Code.** `nedo_lc/hair.py`, `hair_train.py` (NeDO's episodes as in S01, `init_from` = empty, `cloth` or a model path), `hair_eval.py` (`bench` and `sim`, same files and table as `evaluate.py` and `rollout.py`; `--save-trajectory` for the video), `configs/hair.yaml`, a `hair` experiment in `experiments.yaml` (indices 45 to 53, `trainer: hair` in `sweep.py`; the earlier indices are unchanged), `tests/test_hair.py` (9 tests; 50 in all), and `hpc/` (bundle, venv setup, run, status, results) following Project 2's scripts.

**HPC session 1 (job 86837, A100, 2026-12-22 00:29 to 01:13 UTC).** All 9 runs trained to 40,000 steps (about 1,000 steps a minute with 9 runs side by side, GPU 99% busy), with no training failure. Scratch threw away 41 to 74 episodes for blowing up; no fine-tuned run threw away any. Scratch seed 1 failed every validation solve at step 16,000 and recovered by 18,000, as `nedo_full` did in S01. The session ended during scoring.

**Measure changed before any score was read.** The first scoring run showed tuned GD choosing step 4, the largest in its grid, in simulations. Hair now searches steps up to 16 (`HAIR_GD_STEPS` in `hair_eval.py`) and warns if the best is still on the edge; on validation it now picks 4 or 6 (momentum 0.8 or 0.9). Scoring is rerun with the wider grid.

**HPC session 2 (job 86981, A100, 2026-12-22 01:17 to 01:42 UTC): scoring.** The first re-upload of the bundle did not replace the old zip (same name, OOD kept the old file), so the first `run` started with the old grid and was stopped; after deleting and uploading again, `grep HAIR_GD_STEPS` confirmed the new code. Scoring took about 16 minutes: bench (5 settings, with the fixes), sim h300 and h1000 (20 and 60 iterations, with the safeguard) and the video trajectories, side by side. GD now picks steps 4 to 6 (momentum 0.8), inside the grid. **Bug:** `pack.sh` never packed, because its bare `wait` also waited for the GPU logger, which never ends; packed by hand with `submit.sh results` (`p3_hair_1222-0141.tar.gz`, 42 MB) and stopped. Fixed: `wait` now names the four scoring jobs (checked with a stand-in script), bundle rebuilt.

**Results (test problems; verdicts in `strategies.md`).**
- **Simulations, the main win.** Stiffness 300, 20 iterations per step: every learned model leaves 1.6-2.0% of each step undone, against 4.7% for L-BFGS (carried) and 19% for tuned GD; at 60 iterations 0.03-0.05% against 0.08%. Stiffness 1000, 20 iterations: 8.2-9.8% against 14.8%. Stiffness 1000, 60 iterations: L-BFGS is ahead (0.70% against 0.65-1.0%; only the seed-2 fine-tunes beat it). No failed simulation for any solver; the safeguard changes almost nothing.
- **Single hard steps (bench, main).** Learned 5.4-5.6e-3 @60 against L-BFGS 1.1e-2 and tuned GD 5.6e-3; GD leads @150 (6.5e-4 against 8.1-9.8e-4) and L-BFGS from 300. Learned then L-BFGS is best @300 (2.0-2.2e-5). Softer hair (stiffness 30): fine-tuned models ahead to 60 iterations, scratch only to 30 (7.0e-4 against L-BFGS's 4.8e-4 at 60), L-BFGS far ahead late. 10x stiffer (3000): tuned GD best throughout. Longer and denser hair: like main.
- **Scratch against fine-tuning.** HAIR-A's simulation bar met, benchmark bar missed (GD at 150). Fine-tuning: the "a quarter of the steps" bar missed (scratch's final validation level reached after 65-90% of the steps); "as good" met, 1.1x (cloth) and 1.2x (crystal) better at 150. Fine-tuned runs never threw away an episode.

**Video.** `nedo_lc/hair_video.py` renders `trajectories.pt` as side-by-side 3D panels with each solver's score in its title (matplotlib, MP4 through `imageio-ffmpeg`, otherwise GIF). `results/hair/video/hair_h300_20it.mp4`: 240 steps at stiffness 300, 20 iterations per step, L-BFGS, GD and the three seed-0 models. `trajectories.pt` (42 MB) is ignored by git.

**Open.** A hair section for the report; Laxman to confirm where it goes; commit, push `project3-hair` and open a PR into `project3`; add Roshi to the proposal's team line.

## Session 6, 2026-12-20 to 21 (Laxman with Claude): M01, Colab, S01, S02a and S02b

Written afterwards from the commits and `strategies.md`, because this work had no entry. Numbers and verdicts are in `strategies.md`.

- **M01 and G01 (12-20):** carrying the network's memory across time steps fixed the simulation failure without retraining; 30 runs were retrained on a Colab L4 and agree with the CPU runs.
- **S01 (12-20 to 21):** `EpisodePool` trains the way NeDO does, and `rollout.py` scores inside simulations. Two pilots on validation problems led to NeDO's two safety checks and to tuning gradient descent on whole simulations. NeDO's full recipe met its bar; the short version (S01a) and longer single solves did not.
- **S02a and S02b (12-21):** a display with switching pixels. The S01 model beats L-BFGS at stiffness 10 but one seed blows up at 30. Training with the field (3 runs, about 2.75 hours on the L4) removed every failure on the L4 (a later rerun on the Mac has one); its accuracy bar was narrowly missed.

**Models.** The three S02b models were copied from Drive into `runs/field/` in session 7.

## Session 7, 2026-12-21 (Laxman with Claude): review of the execution

**What ran (Mac CPU, no training).** All tests; every table recomputed from the CSV files; gradient descent retuned on a wider grid; the same simulations rescored with longer polishes; the skipped steps counted; hair's rounding error measured; our training loop compared with NeDO's code. The results are in `strategies.md`, "Review of the execution".

**Found and fixed.** No wrong score. A wrong note on how failed simulations enter the medians (S02a-rep), failures of gradient descent and single_long at f30 with 60 iterations that were not mentioned, an overstated line on soft hair (session 5), a comment claiming L-BFGS's memory stays exact under a switching field, `imageio-ffmpeg` missing from `requirements.txt`, the hair video caption not saying that gradient descent is shown with its weaker memory choice, a README without S01 and S02, and no log entry for session 6.

**Optional runs (Mac CPU, 6 jobs side by side, no training).** STEP (`results/steps/`) met both parts of its bar: the learned solver leads while the crystal moves and L-BFGS once it has settled. It also showed one failed simulation for `nedo_field` (f30, 20 iterations, seed 0), caused by the learned step size running away in the last 4 of 60 time steps. S02c (`results/field_high_long/`, finished 2026-12-22) missed its bar: at stiffness 100 and 300 the small lead over L-BFGS at 20 iterations does not grow with 60 or 150 iterations, it disappears. Numbers are in `strategies.md`.

**Open.** R01 (crystal report figures).
