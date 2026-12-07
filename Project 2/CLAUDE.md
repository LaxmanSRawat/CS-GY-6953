# CLAUDE.md - Project 2: Arithmetic Reasoning with LoRA and GRPO

**Competition**: Kaggle `nyu-dl-f26-project-2` (pass the slug explicitly; the CLI default is still Project 1's competition, and `kaggle competitions pages` ignores its argument, so read pages through the Python API: `KaggleApi().competition_list_pages('nyu-dl-f26-project-2')`).
**Deadlines**: Kaggle closes **2026-12-13 23:59 ET** (2026-12-14 04:59 UTC). The report (PDF, at most 8 pages, every member uploads to Brightspace) is due **2026-12-15 23:59 ET**.
**Goal**: the top of the private leaderboard.

**Read before working**: [strategies.md](strategies.md) (every idea, its bar and its result, and "Where things stand") and [session-history.md](session-history.md) (the running log). Follow the same playbook as Project 1: set a bar before each experiment, change one thing at a time, and log rejected ideas as well as adopted ones. **When the user sends `--conclude`**, close the session as the root `CLAUDE.md` describes: append to `session-history.md`, update `strategies.md` if results or plans changed, and update the "Current state" below if it changed.

## Current state

- **The official starter kit is in `starter/`** (unmodified; its CSVs are the files in `data/`), and `common.parse_answer` is now the official parser. It agrees with `starter/reward.py` on all 64,200 saved completions, and no submitted or final run changes.
- **Session 9 ran `hpc/queue_s9.txt` on HPC** (job 69665, 2026-12-09, 3 lanes on one A100; 11 minutes of GPU samples, utilisation mean 60% / median 44%, memory peak 10.2 GB). Its five run folders and logs are on the Mac only: `.gitignore` excludes them.

  | Run | Validation | Easy / Medium / Hard | Format | Notes |
  |---|---|---|---|---|
  | `SB00_base_starter` (frozen base, supplied prompt) | 46.0 | 96 / 39 / 3 | 96.3% | eval only; the Mac gave 46.3 (`B00m_base_starter_mac`) |
  | `SB01_supplied` (supplied GRPO baseline) | 45.7 | 96 / 38 / 3 | 98.7% | 150 steps, 2.5 min (3 lanes), 540,672 parameters, reward 0.369 to 0.525, not submitted |
  | `S01_sft` | no model | | | stopped at the trace coverage check |
  | `SG01_sft_grpo`, `SG02_sft_grpo` | no model | | | skipped, no adapter to start from (`SKIPPED`; `DONE` only means the process exited) |

- **The report's baseline now exists:** `SB00_base_starter` and `SB01_supplied`, not `B01_starter` (our own earlier setting, 0.3 under the official parser). The supplied GRPO baseline is one question below the frozen base. By template (base, then supplied GRPO): `N + N` 96 / 96, `N - N` 96 / 96, `N * N` 76 / 74, `N + N * N` 2 / 2, `(N - N) * N` 6 / 6, `N * N - N` 0 / 0.
- **The SFT warm start is finished and produced no result.** The format gate on HPC: direct (`v3`) 76.3% on format, 29.7% answers right; split (`v7`) 18.7% on format, 27.3% right (`--skip-format-gate` overrode it). Trace collection kept 2,229 traces, but only 35% of `N * N - N` questions had one (at least 50% required). Other templates: `N + N * N` 91%, `N + N` 99.7%, the rest 100%.
- **The method is frozen.** Final recipe: prompt `v3`, starter reward, LoRA r=8 / alpha 16 / dropout 0.05 on q_proj and v_proj (540,672 parameters), groups of 4, 64 completion tokens, KL beta 0.04, lr 5e-5, 2 epochs (900 steps). Three seeds score 99.3 / 98.7 / 99.3 on validation. The token-level `dapo` loss (D01, D02) ties it.
- **Final picks: E02 and D01.** E02 (`runs/E02_v3_2ep`, validation 99.3, public 0.983) is the first. D01 (`runs/D01_v3_2ep_dapo`, validation 99.7, training set 99.2, fresh-420 415 / 420) is the second. Both are submitted (public 0.983 each); select them on the Kaggle Submissions page before the deadline. E03 is not a useful second pick, because its private answers are identical to E02's.
- **Kaggle submissions:**
  - P01: 0.933 (ref 59322371)
  - P02: 0.983 (ref 59332852)
  - E02: 0.983 (ref 59335210)
  - E03: 0.978 (ref 59365640)
  - D01: 0.983 (ref 59380729)
  - D02: 0.983 (ref 59380732)

  On 2026-12-04 at 21:59 UTC we were eighth on the public board, three questions behind the top score of 1.000, which is within noise.
- **What doesn't work:** see `strategies.md`. Prompts that lengthen the working make GRPO collapse into one-line products (`v6` collapsed in 5 of 5 runs, with either loss), so check `split%` in `compare.py` (98 to 99 for healthy runs, 6 to 9 for collapsed ones) before trusting any run.
- **Session 7 (HPC 57430) showed** that `v6` collapses with `dapo` too (D61, D62), so the prompt, not the loss's length bias, causes that collapse.
- **Then:** the report and the public repository. `strategies.md` has the checklist.
- **Git:** the last commit is a520f5ab (starter kit, parser, queued baselines). The changes since, including the SFT code and `queue_s9.txt`, are uncommitted.

## Rules that constrain every decision

- **Base model: Qwen2.5-0.5B-Instruct, frozen.** Train only LoRA adapter parameters, **at most 1,000,000 trainable parameters**. No other pretrained models or adapters, and no separate model. `src/train_grpo.py` refuses an over-limit layout and asserts the trainable count. `python src/common.py` prints the count of common layouts (the starter, rank 8 on q/v, has 540,672).
- **GRPO is required.** An SFT warm start is allowed on the provided training questions and answers only, and if used, the SFT-only result and GRPO's contribution must be reported separately.
- **Data**: train only on `train.csv` (1,800). `validation.csv` (300) is for evaluation and model selection only, never training. No training on test questions, no external data and **no additional generated labelled arithmetic problems**. The training reward may compare against the training labels.
- **Inference**: one greedy completion per question, **at most 128 new tokens**, a fixed prompt template and a fixed answer parser. The prompt must not use the row id or the difficulty label. No sampling, reranking, ensembling, calculators, Python arithmetic, solvers, external LLMs or answer lookup. The response must end with a separate line `FINAL: <integer>`.
- **Select models on validation, the training set and fresh sets only.** Never compute the true values of test expressions to score or compare runs; that is selecting on the test set.
- 5 submissions per day per team. The public board is 30% of the 600 test questions (180), so a public score has a standard error of about 0.03; rank ideas on validation, not the board.
- Deliverables: a public GitHub repository with code, commands, configs, seeds, the final adapter, the submission CSV and the exact inference script, plus the report. The report needs the base model, the supplied GRPO baseline and the final method compared, at least one controlled variation, overall and per-difficulty validation accuracy, the LoRA config and parameter count, the GPU type and training time, a training-reward plot, and representative successes and failures. Course staff may rerun the adapter on a fresh hidden set, so avoid anything tuned to these exact questions.

## Open questions

**Decided 2026-12-07:** generated problems are acceptable as long as they stay out of the training loop. `fresh/fresh420_s0.csv` (`src/make_fresh.py`) qualifies: it only scored finished adapters, including when picking the finals. Disclose it in the report.

- **The `v3` prompt's worked example** `47 * 86 - 39 = 4003` is a made-up labelled problem, and it is part of every training prompt of the final picks (not a training question or reward target).

## Data facts (audit on 2026-12-03)

- Six templates, 300 training questions each (50 per template in validation, 100 in test): easy `N + N` and `N - N` (two-digit operands); medium `N * N` (two-digit times one-digit) and `N + N * N`; hard `(N - N) * N` and `N * N - N` (two-digit times two-digit, minus two-digit). Answers are integers from 0 to 9,644 and never negative. Every label equals the evaluated expression, there are no duplicates, and no expression appears in more than one split.
- Validation has 100 questions per difficulty, so a per-difficulty accuracy has a standard error of about 0.04 and the overall one about 0.025. Compare runs question by question (fixes against breaks), not only by the headline number.

## Code layout and commands

All commands run from `Project 2/`, with `../.venv/bin/python` on the Mac.

- `src/common.py`: the data loader, `template_of` and `TEMPLATE_KEYS`, the prompt templates, the parser, the reward functions (`REWARDS`: `starter` 1 / 0.1 / 0, and `steps`, which adds partial credit for correct lines of working during training only) and the LoRA parameter budget.
  - **Prompts (`PROMPTS`):** worked examples are earlier chat turns, because an example inside the user message gets copied.
    - `starter`: the supplied baseline's prompt, from `starter/reward.py`.
    - `v1`: plain instructions.
    - `v2`: one example.
    - `v3`: the final prompt; it splits two-digit products into tens and units.
    - `v3b`, `v4`, `v6`: rejected variants.
  - **Parser:** the official one: exactly one line starts with `FINAL:`, and the last non-empty line is `FINAL: <int>`.
- `src/evaluate.py`: **the inference script for submissions.** Greedy decoding with every generation option set explicitly (the model's own `generation_config` would otherwise add sampling and `repetition_penalty=1.1`). `--adapter <run>/adapter` or none for the frozen base, `--split validation|test|train`; the prompt defaults to the one the adapter was trained with. `evaluate_split()` writes `<split>_completions.jsonl` and `<split>_summary.json` (overall, per-difficulty and per-template accuracy, format rate and the lenient-parser accuracy), and for the test split `submission.csv`. It sets `USE_HUB_KERNELS=NO` before importing transformers, because transformers 5 otherwise fetches GPU kernels from the Hub, which broke HW3's offline HPC jobs.
- `src/train_grpo.py`: one GRPO run with TRL's `GRPOTrainer`. The defaults are the described starter (LoRA r=8, alpha 16 on q/v, starter reward, group size 4, 64 completion tokens, KL beta 0.04, lr 5e-5, 16 completions per step, 1 epoch). It writes `config.json`, `log.jsonl` (reward, KL and length per step), `adapter/`, the validation and test completions and summaries, `submission.csv` (ready for Kaggle) and `summary.json` (GPU, number of runs sharing it, training minutes, first and last reward, validation accuracy). Each step prints a `[progress]` line with the reward and an ETA. Checkpoints go to `trainer/` every 50 steps (ignored by git), and re-running the same command resumes. Further options:
  - `--prompt`, `--reward`, `--rank`, `--alpha` and `--targets` change the prompt, reward and LoRA layout.
  - `--num-gen`, `--epochs` and `--seed` change the group size, the number of epochs and the seed.
  - `--eval-train` also scores the 1,800 training questions, which are biased but separate runs that tie on validation.
  - `--holdout 300` keeps 50 questions per template out of training and scores them.
  - `--oversample KEY=K` repeats one template's questions.
- `src/compare.py`: judges finished runs from their saved completions in seconds, with no GPU: `cd src && ../../.venv/bin/python compare.py ../runs/<ref> ../runs/<run> ... [--split validation|train|holdout] [--errors N]`. It reports accuracy overall, per difficulty and per template; `split%`, the collapse check; fixes and breaks against the first run; test agreement; and the reward and length trends from `log.jsonl`. Pass run paths one by one, because in zsh a variable holding several paths does not split into separate words.
- `src/make_fresh.py --n 420 --seed 0`: a fresh labelled set from the data's own generator, excluding every provided expression, for **evaluation only** (the rules forbid training on generated problems). Score it with `src/evaluate.py --adapter runs/<run>/adapter --questions fresh/fresh420_s0.csv --out runs/_fresh/<run>`; the Mac reproduces the A100's completions exactly, at about 80 s per 420 questions.
- Smoke test on the Mac (MPS, under a minute): `../.venv/bin/python src/train_grpo.py --out runs/_smoke --limit 8 --max-steps 2 --batch 8 --eval-limit 12 --eval-batch 12`, then delete `runs/_smoke`. Don't run it on an 8 GB Mac: a chain of smoke tests that included this training froze one. The Mac is too slow for real runs (about 10 s per step, and far slower with two processes sharing MPS).
- Kaggle: `../.venv/bin/kaggle competitions submit nyu-dl-f26-project-2 -f runs/<run>/submission.csv -m "<id>: <what>"`, and `... submissions nyu-dl-f26-project-2`, `... leaderboard nyu-dl-f26-project-2 -s`. Submit only after a validation check and with the user's go-ahead, and record every submission in `strategies.md`.

## Compute: NYU HPC only

All GPU work runs on NYU HPC (ood-burst, account `cs_gy_6923-2026fa`, partition `c12m85-a100-1`, one A100 40 GB with 12 vCPUs); the user decided on 2026-12-03 not to use Omen for this project. Every run lands in `runs/<id>_<name>/` and scores the same validation set, so results are comparable across sessions. The scripts in `hpc/` follow the ones that worked for HW3 Q2 on 2026-12-03 (`../hw3/hpc/`), which in turn follow CS-GY-6643 Project 4.

**Several runs per GPU.** One GRPO run on a 0.5B model leaves an A100 mostly idle, because it generates tokens one at a time in small batches (in HW3 Q3 one LoRA lane on Qwen-0.5B kept the GPU about 20% busy and four lanes about 69%; three CLIP runs in HW3 Q2 kept it 88% busy). So `hpc/pack.sh` runs the queue in `hpc/queue.txt` with `LANES` runs at once (default 4, set `P2_LANES`), starts the next pending run as soon as any lane frees, and gives each run `12 / LANES` CPU threads. Put the longest runs first. If a run dies of CUDA out-of-memory, the pack queues it again (at most twice) and drops to one lane fewer. Prompts with two worked examples (`v3`, `v4`) use more memory per run: 5 such lanes ran out of memory on the 40 GB A100 (session 3), so use `P2_LANES=3` or 4 for them. Measured: 4 lanes kept the GPU 71 to 87% busy (median 99%), and 3 lanes 95%. One 2-epoch run takes about 33 to 47 minutes while sharing the GPU. A run is skipped once `runs/<id>/DONE` exists, and an unfinished training run resumes from its last checkpoint, so the same queue can be started again in a new session. Training minutes recorded while lanes share the GPU are inflated (each summary records `parallel_lanes`); for the report's training-time figure, time the final recipe alone or say how many lanes shared the GPU.

**Order of work for a session**

1. On the Mac, edit `hpc/queue.txt` (one line per run: `<id> train|eval <arguments>`, ids from `strategies.md`), then `bash hpc/make_bundle.sh` to build `hpc/p2_hpc_bundle.zip` (about 45 KB: code, data, queue, scripts).
2. Upload the zip to `/scratch/$USER` with the OOD Files page, and in a Jupyter terminal run `cd /scratch/$USER && unzip -oq p2_hpc_bundle.zip && cd cs6953_p2`. Unzipping over an older copy replaces the code and the queue and keeps `runs/`.
3. Once, in a **CPU** session (`n2c48m24`), so no GPU bills while downloading: `bash hpc/submit.sh setup` (a venv at `$SCRATCH/p2_env` from `requirements.txt`, falling back to HW3's uv Python if the node has no Python 3.10+), `bash hpc/submit.sh fetch` (the model into `$SCRATCH/hf_cache`), and `bash hpc/submit.sh check`.
4. In an **A100 Jupyter session**: `bash hpc/submit.sh run`. It starts the pack under `nohup` on the session's own GPU and cancels the session when the pack succeeds, so the GPU stops billing (`--keep` leaves it open). `status` shows each run's last progress line, `results` packs the finished runs early, and `stop` ends everything. `submit` (sbatch from a CPU session) is the fallback; check `sacct -D -j <id>` after 15 minutes and cancel by name (`scancel -n p2-grpo`, never `scancel -u`).
5. Download `results/p2_runs_<job>.tar.gz` through the OOD Files page and unpack it on the Mac with `tar xzf p2_runs_<job>.tar.gz -C "Project 2"`. The archive holds every run without `trainer/`, plus the pack log and the GPU report (`hpc/report_gpu.py`: utilisation, and per run its time, reward and validation accuracy).

Sessions are usually 2 to 3 hours and idle GPU sessions are reclaimed after about 20 minutes, so start the pack right after the session opens. The whole path (queue, lanes, skip on DONE, report, archive) passed a local test on the Mac with a three-run queue on 2026-12-03.
