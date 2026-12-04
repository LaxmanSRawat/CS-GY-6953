# Session history

The running log of Project 2. Each session appends what was done, what worked, what didn't and by how much. Detailed scores live in `strategies.md`.

## Session 1, 2026-12-03: setup, rules, data audit and pipeline

**Rules.** The Kaggle slug is `nyu-dl-f26-project-2`. The competition pages were read through the Kaggle Python API, because the CLI's `pages` command ignores its competition argument and falls back to the default (still Project 1). The task is to adapt the frozen Qwen2.5-0.5B-Instruct with LoRA (at most 1M trainable parameters) and GRPO, on 1,800 synthetic arithmetic questions, with one greedy completion of at most 128 tokens that ends in a `FINAL: <integer>` line. Kaggle closes on 2026-12-13 at 23:59 ET, and the report is due on 2026-12-15. The pages refer to a supplied GRPO baseline, a provided parser and a course handout that did not come with the data, so our own prompt and a strict parser stand in until they arrive.

**Data audit.** There are six templates with 300 training questions each, and every label matches the evaluated expression. No expression repeats within or across splits, answers range from 0 to 9,644, and none is negative.

**Pipeline.** `src/common.py` (prompt, parser, rewards and parameter budget), `src/evaluate.py` (the greedy inference and submission script) and `src/train_grpo.py` (TRL 1.19 `GRPOTrainer` with the starter defaults) passed a smoke test on the Mac. The trainable count of the starter layout is 540,672, which matches the course's figure, and a reloaded adapter reproduced the in-process validation completions exactly. An adapter is only 2.1 MB, so adapters are committed and only the `trainer/` checkpoints are ignored. The model's `generation_config` sets `repetition_penalty=1.1` and sampling, so evaluation sets every decoding option explicitly.

**Frozen base model (B00).** Validation accuracy is 41.3% with the strict parser (easy 54, medium 41, hard 29) but 82.0% with a lenient one, so most of the base model's loss is formatting: it writes `Final answer: FINAL: 28` or `FINAL: 5122.`. The real arithmetic errors are in `N + N * N` (48% even when leniently parsed, which points to order-of-operations mistakes) and two-digit multiplication in `N * N - N` (68%).

**Compute.** Tailscale was stopped on the Mac, so Omen could not be reached. `scripts/omen.sh` (personal, ignored by git) has `push`, `setup` (a new venv at `~/projects/arith-grpo/.venv` from `requirements.txt`), `run`, `eval`, `status` and `fetch`.

**Next (superseded below).** Run the starter baseline B01 and test prompt P01 on the base model.

**Later the same day: HPC instead of Omen, several runs per GPU.** The user chose NYU HPC over Omen for this project, so the Omen helper is gone and `hpc/` follows the scripts that worked for HW3 Q2 the night before (one A100 Jupyter session, `nohup`, three runs at once at 88% GPU utilisation). `hpc/pack.sh` runs `hpc/queue.txt` with 4 lanes by default and starts the next run whenever a lane frees. Runs are skipped once they have `DONE`, and unfinished training resumes, so one queue can span sessions. `hpc/submit.sh` covers `setup`, `fetch`, `check`, `run`, `submit`, `status`, `results` and `stop`, and `hpc/make_bundle.sh` builds the 45 KB upload. Two lessons from HW3 are built in: `USE_HUB_KERNELS=NO` (transformers 5 otherwise fetches Hub kernels, which failed offline), and the uv Python fallback for nodes without Python 3.10+. Each training run now also writes its test predictions and `submission.csv`, and records how many runs shared the GPU, because that inflates its training time. The full path passed a local test on the Mac with a three-run queue on two lanes, including the restart that skips finished runs.

**Prompt finding (P00).** Putting a worked example inside the user message made the base model copy `FINAL: 156` (5% on 60 validation questions). The same example given as an earlier user/assistant turn (`v2`) took the frozen base model to 83.3% on the same 60 questions, with perfect format and one or two short lines per answer. If that holds on all 300, the starter baseline with `v1` is mostly learning format, and GRPO on top of `v2` (P01) can spend its signal on the two weak templates: `N + N * N`, and `N * N - N`, where the model skips the intermediate product.

**Next.** Upload the bundle and run session 1 on HPC: B01, B01s1, P01 and L01 training, with the full-validation evaluations B00 and P00 filling the lanes.

**HPC session 1, first attempt (A100 session 55375).** All six runs failed within seconds with transformers' "Check your internet connection ... offline mode" error. The jobs run with `HF_HUB_OFFLINE=1` and the model was not in `$HF_HOME` on scratch: `fetch` had never been run, and the shared cache held only HW3's `Qwen2.5-0.5B` (base), not the Instruct model. Running `fetch` in the same A100 session downloaded it in about 5 seconds (burst GPU nodes do have internet), `check` passed, and the queue restarted at 23:08 UTC in the same session. Two guards now prevent a repeat. `pack.sh` loads the model offline once before starting any lane; if that fails, it tries one download, and if that fails too it stops with the error and the advice to run `fetch` in a CPU session. `submit.sh status` now prints the exception line of a failed run (instead of the help text after it), and whether the pack is still running. Both paths were tested on the Mac. Logs are appended across attempts, so `status` now reads only the latest attempt in each log and names its job, so that a run still waiting for a lane does not look like it failed again.

## Session 2, 2026-12-03 (evening): first HPC results, a stricter parser, and prompt v2

**What ran.** HPC job 55375 ran the six-run queue in 38 minutes on one A100 with 4 lanes: mean GPU utilisation 75% (median 99%), memory peak 23 GB. Training took 16 to 36 minutes per run while sharing the GPU. `src/compare.py` (new) judges runs from their saved completions, question by question, the way Project 1's compare did.

**The parser finding.** Under the first parser (the last `FINAL:` line anywhere) all four GRPO runs looked alike at 93 to 94. The completions showed why that was misleading: with prompt `v1` the starter runs learned to write a guessed `FINAL: n` first and the working after it, because 64 tokens cut long answers short and the starter reward does not care where the line is. The rules say the response must end with the `FINAL` line, and under a parser that enforces it the starter runs score 56 (51 under a first-`FINAL` parser). So `common.parse_answer` now requires the last non-empty line to be `FINAL: <int>`, the strictest reading, and every number in `strategies.md` uses it. The reward uses the same parser, so new runs are pushed toward the format the rules ask for.

**What worked.** The few-shot prompt `v2` took the frozen base model from 42.0 to 80.3 on all 300 validation questions, and GRPO on top of it (P01) reached 93.7, with every template at 100 except `N * N - N` at 62. P01 scores the same under any of the three parsers, its answers are 24 tokens long, and all 600 test completions end with a valid `FINAL` line. It is the new reference and the first candidate submission.

**What didn't.** Teaching the split of a two-digit by two-digit product through the prompt (`v3`, `v3b`) made the base model worse (68 and 62), because it applied the split to additions or dropped the units product. Training with 128 completion tokens (L01) did not beat P01.

**What limits P01.** By the end of training, 94% of its groups had all four completions scoring alike, so GRPO had almost nothing left to learn from. The session 2 queue targets that: more epochs (E01), groups of 8 (G01), three times as many `N * N - N` questions (C01), the `v3` prompt under GRPO (P02), and a second seed (P01s1) to measure the spread.

**First submission.** With the user's go-ahead, P01 was submitted at 23:57 UTC (ref 59322371) and scored **0.933** public, second of four teams, two questions behind the leader (0.944). It matches the validation score of 93.7, so validation tracks the board. The team appears on Kaggle under the user's name alone.

## Session 3, 2026-12-04 (just after midnight UTC): GRPO learns to split products

**What ran.** HPC job 55476, five runs at once on one A100 in 34 minutes (mean utilisation 82%, median 99%). Memory peaked at 39.2 of 40 GB, mostly because of the 8-completion lane (G01), so 5 lanes is the ceiling when one of them uses groups of 8.

**What worked.** P02, GRPO with prompt `v3`, reached **99.0** on validation (hard 97), against 93.7 for P01, with 18 fixes and 2 breaks. Its `N * N - N` accuracy went from 62 to 94. The interesting part is that the same prompt made the frozen model worse (68), because it split products only partly or split additions too. GRPO rewarded the completions that did the full split and got the answer right, and after 450 steps the model splits every two-digit product (`66 * 70 = 4620`, `66 * 8 = 528`, `4620 + 528 = 5148`). The prompt supplied a method that the base model could not yet use reliably, and the reward made it reliable. Completions stay short (at most 62 tokens).

**What didn't.** Every other change to P01 (two epochs, groups of 8, three times as many `N * N - N` questions) was within noise of P01's seed spread (under 1 point). They gave GRPO more of the same signal, but a model that multiplies two-digit numbers in one line has no correct method to reinforce, so more training of that kind could not help.

**Second submission.** With the user's go-ahead, P02 was submitted at 04:55 UTC (ref 59332852) and scored **0.983** public (177 of 180), fourth of six teams. The three teams above have 179, 178 and 178, so the top four are within two questions. Validation (99.0) and public again agree within noise.

**Next.** Decide what to test when validation can no longer tell runs apart (P02 misses 3 of 300).

**Session 3 queue (built 2026-12-04).** P02 is the reference. Four runs, each one change from it: a second seed (P02s1), two epochs (E02), groups of 8 (G02), and prompt `v4` (P03). `v4` adds subtraction of a two-digit number in two steps, because two of P02's three validation errors are borrows. P03 also trains with 96 tokens, because `v4`'s worked example alone is 76 tokens (Qwen's tokenizer gives each digit its own token), so the 64-token limit would have cut every correct answer short. Validation can no longer separate good runs, so `train_grpo.py --eval-train` also scores the 1,800 training questions and `compare.py --split train` compares them, with P02 and P01 scored the same way by two eval lanes. The pack also sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, because session 2 peaked at 39.2 of 40 GB.

**Session 3, first attempt (A100 session 56158): out of GPU memory.** All four training runs died of CUDA out-of-memory within minutes; the two train-set evaluations finished. The `v3`/`v4` prompts carry two worked examples, so every training process holds longer sequences than the `v2` runs did, and session 2 had already peaked at 39.2 of 40 GB with 5 lanes. No checkpoint had been written, so nothing was lost. The user is restarting the four runs with `P2_LANES=3`. `pack.sh` now handles this by itself: a run whose latest attempt died of `OutOfMemoryError` goes back to the end of the queue (at most twice; training resumes from its last checkpoint), and the pack runs one lane fewer from then on, shrinking at most once per two minutes so that several runs failing together count once. Tested on the Mac with a fake Python covering a one-time OOM, a run that always OOMs, and an ordinary failure.

## Session 4, 2026-12-04 (morning UTC): session 3 results

**What ran.** HPC job 56158, restarted with 3 lanes after the out-of-memory failure: E02, G02 and P03 together, then P02s1, in 48 minutes (mean utilisation 87%). Memory still peaked at 39.5 GB with 3 lanes, so PyTorch's per-process caches grow to fill whatever is free; the lane count sets how many runs share that room, not a fixed size per run.

**The training set as a second judge.** P01 scores 93.7 on both validation and the training questions, so one epoch of GRPO hardly memorises them, and the 1,800 training questions (600 hard) separate runs that tie on 300 validation questions. A second seed of P02 dropped three validation questions (98.0) but matched P02 on the training set (98.3 against 98.2), so the method sits at about 98.2 to 98.5, and P02's 99.0 was slightly lucky.

**What worked.** Two epochs (E02) are the best run: 99.3 on validation and 99.1 on the training set, with 20 fixes and 3 breaks against P02 there. The catch is that E02 trained on each of those questions twice, so the training set flatters it, and validation confirms the direction by only one question. Groups of 8 (G02) helped a little (training set fixes 11, breaks 3).

**What didn't.** Prompt `v4` (subtracting a two-digit number as tens then units) did not fix the borrow errors it was aimed at.

**What is left.** E02's errors on the training set are mostly the final subtraction of a 4-digit and a 2-digit number, usually off by exactly 100, a borrow across the hundreds.

**Third submission.** With the user's go-ahead, E02 was submitted at 06:16 UTC (ref 59335210) and scored 0.983 public, the same as P02. That was expected: the two differ on only 4 of 600 test answers, so the public 180 could move by a question at most. Its expected private score is slightly higher on the validation and training-set evidence. Still fourth on the public board (0.994, 0.989, 0.989, 0.983).

**Session 4 queue (built 2026-12-04).** E02 is the reference. Two new options: `--holdout 300` keeps 50 training questions of every template out of training (a fixed sample) and scores them at the end, and `--reward steps` gives partial credit for each correct line of working (a right answer with a wrong line earns 0.8 instead of 1.0, and a wrong answer earns 0.1 plus up to 0.4 for its correct lines). The step checker evaluates only digits, `+`, `-`, `*` and parentheses, and it runs only inside the training reward, never at inference; the report should say so plainly. The queue: H01/H02 (1 and 2 epochs on the same 1,500 questions, scored on the 300 held out, the unbiased test of E02's gain), E03 (E02 with groups of 8), R01 (E02 with the steps reward) and T01 (E02 at temperature 1.2), on 4 lanes, now the default.

## Session 5, 2026-12-04 (evening): session 4 results and an unstable start

**What ran.** HPC job 56756, five runs on 4 lanes in 77 minutes. E03 ran out of memory in its first minute; the new retry put it back in the queue, dropped to 3 lanes, and it finished. Mean utilisation 71% (median 99%), memory peak 38.7 GB.

**Results.** E03 (E02 with groups of 8) reached 99.7 on validation, but on the training set it ties E02 (fixes 6, breaks 9), and the two agree on 599 of 600 test answers, so they are the same model in practice. The `steps` reward (R01) changed nothing (99.3, training set fixes 3, breaks 6).

**The collapse.** T01 (temperature 1.2) and H02 (2 epochs on 1,500 questions) both scored about 95, losing only on `N * N - N`. Both had stopped splitting two-digit products: 6% of their products are split against 98% in every other `v3` run, and their one-line products are right only about two-thirds of the time. The switch happened in the first tenth of training (mean completion length fell from 26 to 24 tokens and the reward levelled off near 0.93 instead of 0.98). GRPO has two ways to answer these questions, splitting (longer, right about 95% of the time) and one-line (shorter, right about 65%), and an early drift can lock a run into the worse one. It happened in 2 of 10 runs. A final model must therefore be checked for its split rate, not only its accuracy.

**What the holdout did show.** H01 scored 97.7 on its 300 held-out training questions and 98.0 on validation, so one epoch barely memorises, and the training-set comparisons used since session 3 are fair. Whether the second epoch helps stays open, because H02 collapsed before its second epoch started.
