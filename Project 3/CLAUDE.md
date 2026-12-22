# CLAUDE.md - Project 3: Learned Optimizer for Liquid Crystals

**Task**: open-ended deep learning project. We apply the training recipe of NeDO (a small learned optimizer for cloth, [github.com/zhojyu/nedo](https://github.com/zhojyu/nedo)) to nematic liquid crystals and study what makes the learned solver fast and stable.
**Deadline**: report and code due **2026-12-22 23:59 ET**. The course brief (`project3.pdf`, not in the repo) requires crediting external code and any LLM help, and every member must understand what is submitted.
**Team**: Laxman Singh Rawat, Yathin Reddy Duvuru and Roshi Bhati (hair, session 5).

**Read before working**: [proposal.md](proposal.md) (research question, experiments A to E, hypotheses), [strategies.md](strategies.md) (every experiment, its bar and its result, and "Where things stand") and [session-history.md](session-history.md) (the running log). **When the user sends `--conclude`**, close the session as the root `CLAUDE.md` describes.

## Current state (2026-12-21, after S01, S02, hair and a review)

- **Review (2026-12-21):** code, scores and documents were checked against each other; no score changed. The checks and two cautions for quoting simulation scores are in `strategies.md`, "Review of the execution".
- **S02b models:** `runs/field/nedo_field_s0` to `s2` (copied from Drive 2026-12-21).
- **The first 33 training runs are done** (3 seeds each, CPU only) and evaluated on 16 test problems. Results are in `results/<experiment>/results.csv` and `results/logs/*.log`; the summary is in `strategies.md`.
- **Headline (benchmark, random starts):** the base learned solver beats tuned gradient descent and L-BFGS at 60 iterations (4.6e-3 against 1.1e-2) and 150 iterations (4.0e-4 against 2.4e-3), ties L-BFGS at 300 and loses at 500. Learned for 30 iterations then L-BFGS is the most accurate (1.5e-10 at 500). No base test problem failed.
- **Headline (simulation, M01):** carrying the network's memory across time steps, with no retraining, fixes the simulation failure. Median share of each step undone with memory reset, then carried: base 46% to 0.01% at 60 iterations per step and 94% to 3.0% at 20 (L-BFGS 0.00% and 0.19%). A check with 3 seeds and 4 starts on a 32x32 grid agrees (`results/memory_check/`). The three committed videos still show the reset version. AdamW and the cloth model still fail. At stiffness 300 with memory carried base leaves 37-42% at 60 iterations (S01 scoring).
- **GPU replication:** 30 runs retrained on Colab agree with the CPU runs on every main claim, except that 3-step memory's late advantage shrinks from 3x to 1.3x. Table in `strategies.md`.
- **What NeDO's training does (read from its code, 2026-12-20; `train.yaml`, `nedo/train/pool.py`, `runner.py`):** each training problem is a simulation of 1 to 128 time steps (a longer length unlocks every 5,000 steps, the newest six are in use, at most 2 slots each for 32, 64 and 128). An episode gets 10, 20 or 30 iterations per time step, fixed for the whole episode. The next time step starts from the network's own result, and the network's memory is kept until the episode ends. A random 8 of 12 episodes train at each step, for 500,000 steps, learning rate 1e-4 to 1e-7 (cosine), no gradient clipping. It throws away an episode whose shape is wrong when a time step ends, and skips updates with non-finite gradients; without these two checks one of our pilot runs destroyed its own weights. `main/base` instead trains on single solves from noise for 8,000 steps at 1e-3 with clipping. **S01 reproduces NeDO's version** (`horizons` in the config switches it on).
- **What cannot match NeDO:** its cloth has momentum and is always pushed by a moving body. Our crystal only relaxes, so late time steps become nearly trivial. By time step 64 the gradient falls below 32-bit rounding error, which is why S01 does the physics in 64-bit.
- **GPU timing (T01, L4):** per iteration, learned / L-BFGS / GD: 3.6 / 5.5 / 2.1 ms on a 32 grid, 6.6 / 5.3 / 2.1 on 64. On CPU it was 15 / 4 / 1.2. The learned solver beats L-BFGS in seconds on the small grid; tuned GD stays competitive in seconds.
- **GPU files (from Drive, 2026-12-21):** S01 models in `runs/episodes` and `runs/nedo`; the 30 GPU retrainings in `runs/gpu/` (the S01 tables use *these* base and history3 models, not Yathin's CPU ones in `runs/main`); GPU scores in `results/gpu/`; memory-carried videos in `results/videos/*_carry.mp4`.
- **Next:** see "Next steps" below. Laxman does them in Claude Code on his Mac.
- **Git:** branch `project3` holds everything: code, Yathin's runs (`runs/`) and results, the videos and video code, and these context files (session 4 commits). The repository is public, so Colab clones it without a token. Claude on Laxman's Mac can push (`git push origin project3`); Colab only sees what is pushed.

## Next steps (updated 2026-12-21, in order)

Laxman wants the execution as strong as possible, with something substantial to show the professor, and wants S01 done.

1. **S01 is finished** (2026-12-21; `results/gpu/s01_tables.txt`, verdicts in `strategies.md`). NeDO's full recipe (`nedo/nedo_full`) is the best learned model and met its bar in all three seeds; it beats L-BFGS in simulations only at stiffness 10 with 20 iterations per step.
2. **VST-carry** (last cell of notebook section 6): low priority, because the S01 scoring already shows base failing at stiffness 300 with memory carried.
3. **Bring the Drive files into the repo:** done 2026-12-21.
4. **S02, a display with switching pixels:** our counterpart to the moving body that keeps pushing NeDO's cloth. S02a (S01 models, no retraining; `results/field/`): NeDO's recipe clearly beats L-BFGS at stiffness 10, but one seed blows up at stiffness 30. **S02b is finished** (2026-12-22; `results/field_s02b/`): trained with the field in half of the episodes (3 runs of 500,000 steps on a Colab L4, notebook section 9), `field/nedo_field` has no failed simulation on the L4 without the safeguard (1 of 24 at f30 in a rerun on the Mac, against 7 of 24 for nedo_full) and beats L-BFGS at both field stiffnesses with 20 iterations, with the same accuracy as nedo_full. Its bar (more accurate than nedo_full in every seed) is missed by one seed at each stiffness, and one seed is much worse without a field at stiffness 10. Yathin's own S02a run on their Mac agrees (`results/field/sim.csv`, `field_safeguard/`) and adds stiffness 100 and 300 (`results/field_high/`): with the safeguard `nedo_full` stays slightly ahead of L-BFGS there, but every solver leaves 40-60% undone at 20 iterations. **S02c is finished** (2026-12-22; `results/field_high_long/`): its bar is missed. With the safeguard `nedo_full` is level with L-BFGS at stiffness 100 with 60 iterations, behind at 300, and far behind at both with 150.
5. **Report**, due 2026-12-22 23:59 ET. Then merge `project3` into `main`.
6. **Hair (HAIR-A to C, branch `project3-hair`): trained and scored** (NYU HPC, 2026-12-22; `runs/hair/`, `results/hair/`, verdicts in `strategies.md`, log in `session-history.md` session 5). In test simulations at stiffness 300 with 20 iterations per step every learned model leaves 1.6-2.0% undone against 4.7% for L-BFGS; on single hard steps tuned GD leads from 150 iterations. Fine-tuning (cloth or crystal) trains without blow-ups but ends only 1.1-1.2x better than scratch. Video: `results/hair/video/hair_h300_20it.mp4`. Merged into `project3` (PR #4, follow-up PR #5).

Colab: open `https://colab.research.google.com/github/LaxmanSRawat/CS-GY-6953/blob/project3/Project%203/notebooks/colab.ipynb`. Colab Pro had 60 compute units before the 2026-12-20 run; when they run out, move to NYU HPC (`cs_gy_6923-2026fa`, see `Project 2/hpc/`).

## Rules we hold ourselves to

- **Data split:** problems are generated from separate seed ranges for training (0+), validation (1,000,000+) and test (2,000,000+). Test problems give final numbers only; nothing is tuned on them.
- **Fair baselines:** gradient descent is re-tuned on validation problems for every setting and every iteration budget; the learned solver gets no per-setting tuning. In simulations, L-BFGS and gradient descent also get to carry their memory between time steps, and gradient descent is tuned on simulation time steps rather than random starts.
- **One cost unit:** one iteration is one energy-and-gradient evaluation, for every solver (L-BFGS's rejected line-search trials count).
- **Model kept:** always the final model of a run, never the best on validation.
- **Seeds:** compare variants on 3 training seeds; report the median of per-seed medians and say when seeds disagree.
- **Two quality measures:** relative gradient norm (did it converge) and energy gap against L-BFGS at 500 (did it find a good minimum). The landscape has many minima, so energy differences under about 1% are noise on 16 problems.
- **Credit:** `nedo_lc/model.py` is adapted from NeDO (Apache-2.0, `LICENSE-NeDO`); everything else is ours. Claude helped write the code and documents.

## Code layout and commands

All commands run from `Project 3/`. Python 3.10+ and PyTorch 2.9+ (Muon). `python -m pytest -q` runs 52 tests in about 15 seconds.

- `nedo_lc/problem.py`: the energy (nematic `(|a|^4 + |b|^4 - 2(a.b)^2)/4` per neighbour pair, or polar `|a-b|^2/2`), `fixed_problem(split, ...)` and the seed ranges.
- `nedo_lc/model.py`: the network (113,574 parameters), options `history` (past gradients and updates) and `scale_mode` (`global`, `per_node`, `fixed`); `load_nedo_cloth_weights` loads NeDO's released cloth checkpoint.
- `nedo_lc/solvers.py`: `solve_gd`, `tune_gd`, batched `solve_lbfgs`, `solve_learned` (with `max_step` cap and `safeguard`), `solve_hybrid` (learned then L-BFGS).
- `nedo_lc/train.py`: self-supervised training (loss = energy after one update). `python -m nedo_lc.train --config configs/base.yaml --out runs/x/name_s0 --set key=value`. `Pool` holds single solves; `EpisodePool` holds NeDO's simulations and is used when `horizons` is set. `ckpt_every` saves a resume point.
- `nedo_lc/sweep.py` + `configs/experiments.yaml`: the 54 planned runs (45 crystal, 9 hair). `--list`, `--experiment NAME`, `--index I`, `--jobs N` (N runs side by side on one GPU, one log each). Finished runs are skipped.
- `nedo_lc/evaluate.py`: test scoring. `--runs ... --out results/x [--fixes] [--settings main soft stiff_x10 order_x10 grid64 grid128]`.
- `nedo_lc/rollout.py`: scoring inside simulations (`--runs ... --out ... --settings k10 k30 k300 f10 f30 f100 f300 --split val|test --safeguard --resume --learned-only`; `steps.csv` has the score at each time step; `--resume` keeps the rows already in `sim.csv`, and every row prints a progress line). The `f` settings have the switching pixels (`display_field` in `problem.py`). Every solver can carry its memory, classical ones included, and gradient descent is tuned on validation simulations.
- `nedo_lc/plots.py`: `convergence`, `training`, `texture` figures.
- `nedo_lc/video.py` + `nedo_lc/video_render.py`: the simulation videos (`simulate`, then `render`). Needs `external/nedo` (clone of NeDO) for the cloth-model panel, `opencv-python-headless`, `cairocffi` and ffmpeg. Simulation files are about 75 MB and are not committed (`results/videos/sims/` is ignored).
- `nedo_lc/hair.py`, `hair_train.py`, `hair_eval.py`: hair, the second physics. 32 strands x 32 nodes on a moving head (momentum, stretch, bend, gravity, head contact, neighbouring strands apart; no twist). `hair_train` = NeDO's episodes as in S01 with `init_from` (empty, `cloth`, or a model.pt path); `hair_eval bench|sim`, same files as `evaluate.py`/`rollout.py`, energy gap = share of the possible drop left (hair energy can be negative). Runs: `sweep --experiment hair` (indices 45 to 53).
- `nedo_lc/hair_video.py`: side-by-side 3D video of `hair_eval sim --save-trajectory` output (`--traj ... --out x.mp4`; MP4 through `imageio-ffmpeg`, otherwise GIF).
- `hpc/` (hair on NYU HPC, after Project 2's scripts): `make_bundle.sh` on the Mac, then `submit.sh setup|check|run|status|results|stop` on OOD.
- `slurm/sweep.sbatch` (NYU Torch array job, account not yet set), `slurm/vps_queue.sh` (Yathin's sequential CPU queue), `notebooks/colab.ipynb` (quick and full modes).

## Compute so far

- Laxman's sessions with Claude: a 2-core CPU container. Training about 72 ms per step (32x32 grid, batch 8).
- Yathin's VPS: 2 vCPU, 11 GB, CPU only, `slurm/vps_queue.sh`, about 28 minutes per 8,000-step run (optimizer, ablation, energy experiments; log in `logs/vps_queue.log`).
- The main and horizon runs took about 6 minutes each on a faster machine; check with Yathin which before quoting training times.
- Colab L4 (2026-12-20): 15 ms per training step, 2 minutes per 8,000-step run; 30 runs, the evaluations and two simulations in one session.
- NYU HPC (ood-burst, account `cs_gy_6923-2026fa`, A100 `c12m85-a100-1`), hair only, 2026-12-22: the 9 hair runs side by side at about 1,000 steps a minute each (GPU 99% busy), 40,000 steps in about 45 minutes (job 86837); scoring about 16 minutes (job 86981). OOD sessions were 1 hour, so training and scoring took two sessions; runs resume from checkpoints. Re-uploading a bundle with the same name did not replace the old one: delete it first and check with `grep`.
