# CLAUDE.md - Project 3: Learned Optimizer for Liquid Crystals

**Task**: open-ended deep learning project. We apply the training recipe of NeDO (a small learned optimizer for cloth, [github.com/zhojyu/nedo](https://github.com/zhojyu/nedo)) to nematic liquid crystals and study what makes the learned solver fast and stable.
**Deadline**: report and code due **2026-12-22 23:59 ET**. The course brief (`project3.pdf`, not in the repo) requires crediting external code and any LLM help, and every member must understand what is submitted.
**Team**: Laxman Singh Rawat and Yathin Reddy Duvuru (from the git history; add anyone missing).

**Read before working**: [proposal.md](proposal.md) (research question, experiments A to E, hypotheses), [strategies.md](strategies.md) (every experiment, its bar and its result, and "Where things stand") and [session-history.md](session-history.md) (the running log). **When the user sends `--conclude`**, close the session as the root `CLAUDE.md` describes.

## Current state (2026-12-20, after session 3)

- **All planned experiments are done** (33 training runs, 3 seeds each, CPU only) and evaluated on 16 test problems. Results are in `results/<experiment>/results.csv` and `results/logs/*.log`; the summary is in `strategies.md`.
- **Headline (benchmark, random starts):** the base learned solver beats tuned gradient descent and L-BFGS at 60 iterations (4.6e-3 against 1.1e-2) and 150 iterations (4.0e-4 against 2.4e-3), ties L-BFGS at 300 and loses at 500. Learned for 30 iterations then L-BFGS is the most accurate (1.5e-10 at 500). No base test problem failed.
- **Headline (simulation videos, session 3):** inside a 120-step time-stepping simulation, **L-BFGS beats every learned model.** The models trained only on random starts; after the first time step every solve starts from a smooth, nearly relaxed state they never saw. At 60 iterations per step the base model leaves a median 46% of each step's energy drop undone, the 3-step-memory model 0.00% (matching L-BFGS), gradient descent 2%. This qualifies the benchmark headline and must be in the report.
- **Why, per NeDO's code (checked 2026-12-20):** NeDO trains on short simulations, not single solves. Each episode runs 1 to 128 time steps (longer ones unlocked every 5,000 training steps, at most 2 slots each for 32, 64 and 128), each time step gets 10, 20 or 30 iterations, the next time step starts from the network's own result, and **the network's memory (last gradient, last update and learned step size) carries over between time steps**; it is reset only for a new episode (`nedo/solver/solver.py`: `finish()` keeps `state.history`). Our training solves one time step from random noise and resets the memory, and our `solve_learned` (so also the videos) resets it every time step, so each step starts with a step size of 1e-4. Our project therefore does not yet reproduce NeDO's training recipe; the report must say so. Same in both: the loss (energy after one update, gradients through that one update only).
- **Not yet measured:** time on a GPU. On CPU the learned solver costs about 15 ms per iteration against 1.2 ms (GD) and 4 ms (L-BFGS), so in seconds it loses. Claims are about iterations unless GPU timings say otherwise.
- **Next:** see "Next steps" below. Laxman will do them in Claude Code.
- **Git:** branch `project3` on GitHub has the code, Yathin's runs and results (last commit edc34e07, 2026-12-18). The videos, `nedo_lc/video.py`, `nedo_lc/video_render.py`, the README section on videos and these three context files exist only in the local folder until someone commits them. The local folder has no copy of Yathin's runs: pull `project3` before rerunning anything that needs `runs/main`, `runs/ablation` or `runs/optimizer`. Claude cannot push to this repository (no GitHub App access), so the team commits and pushes.

## Next steps (decided 2026-12-20, in order)

1. **M01: test carrying the memory across time steps, no retraining.** Add `state=None` to `solve_learned` and return the final state on the `Trace`, so a caller can pass it into the next time step. Add `--carry-memory` (and `--device`) to `nedo_lc/video.py simulate`. Rerun the 60- and 20-iteration video simulations (stiffness 10, seed-0 models) with memory carried and compare the median share undone against the current videos (base 46% and 94%; 3-step memory 0.00% and 90%). This splits the gap into "memory reset" and "never trained on later time steps". Bar in `strategies.md`.
2. **G01: make Colab the training machine.** Already done in code: `train`, `evaluate` and `sweep` pick CUDA automatically (`--device`). Still to do:
   - `nedo_lc/video.py` runs on CPU only; add a device option.
   - `notebooks/colab.ipynb` clones the default branch (`main`, no Project 3 yet): clone with `--branch project3` (or merge first), and set `REPO_URL` to `https://github.com/LaxmanSRawat/CS-GY-6953.git`.
   - Add notebook cells for T01 (GPU timing), M01, S01 and the videos. Runs and results already save to Drive at `MyDrive/nedo_lc`.
   - Put the notebook in Laxman's Google Drive (Colab Pro, 60 compute units) so he can open it in Colab. Claude in this chat has no Drive connector, so upload it by hand or open it from GitHub in Colab.
   - Check whether a GPU is faster at batch 8 on a 32x32 grid: the network is small, so the GPU may sit idle. If so, raise `batch_size` and retrain the base model at the same batch so comparisons stay fair.
3. **S01: NeDO-style training across time steps.** New config keys, all off by default so old runs stay reproducible: `episode_steps` (time steps per episode, NeDO-style unlocking such as [1, 2, 4, 8, 16, 32], one new length per `unlock_every` training steps), `step_budgets` (iterations per time step, NeDO uses [10, 20, 30]) and `carry_memory: true`. In `train.Pool.advance`, when a problem's iteration budget ends, start its next time step from the current state (`n0 = n`) and keep the network state; after its time steps run out, draw a fresh random problem and reset the state. Add an experiment `timestep` to `configs/experiments.yaml` (3 seeds), evaluate it on the benchmark and in the 60- and 20-iteration videos. Bar in `strategies.md`.
4. **Report** (due 2026-12-22 23:59 ET): benchmark results, ablations, videos, the NeDO training difference and whatever M01 and S01 show. Then merge `project3` into `main`.

## Rules we hold ourselves to

- **Data split:** problems are generated from separate seed ranges for training (0+), validation (1,000,000+) and test (2,000,000+). Test problems give final numbers only; nothing is tuned on them.
- **Fair baselines:** gradient descent is re-tuned on validation problems for every setting and every iteration budget; the learned solver gets no per-setting tuning.
- **One cost unit:** one iteration is one energy-and-gradient evaluation, for every solver (L-BFGS's rejected line-search trials count).
- **Model kept:** always the final model of a run, never the best on validation.
- **Seeds:** compare variants on 3 training seeds; report the median of per-seed medians and say when seeds disagree.
- **Two quality measures:** relative gradient norm (did it converge) and energy gap against L-BFGS at 500 (did it find a good minimum). The landscape has many minima, so energy differences under about 1% are noise on 16 problems.
- **Credit:** `nedo_lc/model.py` is adapted from NeDO (Apache-2.0, `LICENSE-NeDO`); everything else is ours. Claude helped write the code and documents.

## Code layout and commands

All commands run from `Project 3/`. Python 3.10+ and PyTorch 2.9+ (Muon). `python -m pytest -q` runs 24 tests in about 20 seconds.

- `nedo_lc/problem.py`: the energy (nematic `(|a|^4 + |b|^4 - 2(a.b)^2)/4` per neighbour pair, or polar `|a-b|^2/2`), `fixed_problem(split, ...)` and the seed ranges.
- `nedo_lc/model.py`: the network (113,574 parameters), options `history` (past gradients and updates) and `scale_mode` (`global`, `per_node`, `fixed`); `load_nedo_cloth_weights` loads NeDO's released cloth checkpoint.
- `nedo_lc/solvers.py`: `solve_gd`, `tune_gd`, batched `solve_lbfgs`, `solve_learned` (with `max_step` cap and `safeguard`), `solve_hybrid` (learned then L-BFGS).
- `nedo_lc/train.py`: self-supervised training (loss = energy after one update). `python -m nedo_lc.train --config configs/base.yaml --out runs/x/name_s0 --set key=value`.
- `nedo_lc/sweep.py` + `configs/experiments.yaml`: the 33 planned runs. `--list`, `--experiment NAME`, `--index I`. Finished runs are skipped.
- `nedo_lc/evaluate.py`: test scoring. `--runs ... --out results/x [--fixes] [--settings main soft stiff_x10 order_x10 grid64 grid128]`.
- `nedo_lc/plots.py`: `convergence`, `training`, `texture` figures.
- `nedo_lc/video.py` + `nedo_lc/video_render.py`: the simulation videos (`simulate`, then `render`). Needs `external/nedo` (clone of NeDO) for the cloth-model panel, `opencv-python-headless`, `cairocffi` and ffmpeg. Simulation files are about 75 MB and are not committed (`results/videos/sims/` is ignored).
- `slurm/sweep.sbatch` (NYU Torch array job, account not yet set), `slurm/vps_queue.sh` (Yathin's sequential CPU queue), `notebooks/colab.ipynb` (quick and full modes).

## Compute so far

- Laxman's sessions with Claude: a 2-core CPU container. Training about 72 ms per step (32x32 grid, batch 8).
- Yathin's VPS: 2 vCPU, 11 GB, CPU only, `slurm/vps_queue.sh`, about 28 minutes per 8,000-step run (optimizer, ablation, energy experiments; log in `logs/vps_queue.log`).
- The main and horizon runs took about 6 minutes each on a faster machine; check with Yathin which before quoting training times.
- NYU HPC and Colab have not been used yet.
