# Project 2: arithmetic reasoning with LoRA and GRPO

CS-GY-6953 Deep Learning, NYU, Fall 2026. Kaggle competition `nyu-dl-f26-project-2`, team **a-team**:
Laxman Singh Rawat (lr3531), Yathin Reddy Duvuru (yd3288) and Roshi Bhati (rb6161).

We adapt a frozen **Qwen2.5-0.5B-Instruct** with a LoRA adapter of 540,672 trainable parameters (the limit is 1,000,000) and train it with GRPO (TRL's `GRPOTrainer`) on the 1,800 provided arithmetic questions. The final model, **E02**, is the starter recipe with one change: the prompt `v3`, whose worked example splits a two-digit product into two easy ones (`47 * 86` as `47 * 80` plus `47 * 6`). It is trained for two epochs instead of one.

| Model | Validation | Easy | Medium | Hard | Kaggle public |
|---|---|---|---|---|---|
| Frozen base model, starter prompt (B00) | 42.00 | 49 | 35 | 42 | |
| Supplied GRPO baseline, our run (B01) | 55.67 | 18 | 64 | 85 | |
| **Final model E02** (prompt `v3`, 2 epochs) | **99.33** | 100 | 100 | 98 | **0.983** |
| Second pick X04 (E02 + 1 epoch, groups of 8) | 99.33 | 100 | 100 | 98 | 0.978 |

The report is [`report/report.tex`](report/report.tex), with a preview build in `report/report_preview.pdf`. The notebook [`p2_results.ipynb`](p2_results.ipynb) prints the parameter count and the validation accuracy (overall and by difficulty), runs the four models above again on the validation set, plots the training reward, and shows successes and failures. Its outputs are saved in the notebook.

## What to find where

| Deliverable | Path |
|---|---|
| Final LoRA adapter (E02, about 2 MB) | [`runs/E02_v3_2ep/adapter/`](runs/E02_v3_2ep/adapter) |
| Final submission CSV | [`runs/E02_v3_2ep/submission.csv`](runs/E02_v3_2ep/submission.csv) |
| Exact inference script | [`src/evaluate.py`](src/evaluate.py) (prompt and parser in [`src/common.py`](src/common.py)) |
| Training script | [`src/train_grpo.py`](src/train_grpo.py) |
| Configuration and seed of a run | `runs/<id>/config.json` (every argument, the GPU, the package versions) |
| Training log (reward, KL, length per step) | `runs/<id>/log.jsonl` |
| Every completion and its score | `runs/<id>/{validation,test,train}_completions.jsonl` and `*_summary.json` |
| Second submission (X04) | [`runs/X04_E02_g8_ms4/`](runs/X04_E02_g8_ms4) (adapter and `submission.csv`) |
| Results notebook | [`p2_results.ipynb`](p2_results.ipynb) |
| Report and the script behind its numbers | [`report/`](report) (`make_report_data.py` rebuilds every table and plot from `runs/`) |
| Experiment log and decisions | [`strategies.md`](strategies.md) (every idea with its bar and result), [`session-history.md`](session-history.md) |

Every run named in the report has a folder in `runs/` with its config, log, completions and adapter. Trainer checkpoints are left out, because they serve only to resume training.

## Setup

Python 3.12 or newer. From this folder:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch                       # the build for your CUDA version, see pytorch.org
pip install -r requirements.txt         # transformers 5.25.1, peft 0.22.0, trl 1.19.0, accelerate 1.16.0, datasets 5.1.0
```

The data are in `data/` (`train.csv`, `validation.csv`, `test.csv`, `sample_submission.csv`). The base model, `Qwen/Qwen2.5-0.5B-Instruct`, is downloaded from Hugging Face on first use (about 1 GB). On a machine without internet access, download it once and set `HF_HUB_OFFLINE=1`.

## Inference (reproduces the submission)

Inference is the same everywhere: the prompt the adapter was trained with, read from its `config.json`. The script makes one greedy completion per question, at most 128 new tokens, and parses it with the starter parser, which needs a last line `FINAL: <integer>`. Nothing is sampled, reranked or computed outside the model.

```bash
# validation accuracy, overall, by difficulty and by template (about 3 minutes on an Apple-silicon Mac, seconds on a GPU)
python src/evaluate.py --adapter runs/E02_v3_2ep/adapter --split validation --out runs/check_E02

# test predictions and the Kaggle file runs/check_E02/submission.csv
python src/evaluate.py --adapter runs/E02_v3_2ep/adapter --split test --out runs/check_E02

# the frozen base model, for comparison (starter prompt v1)
python src/evaluate.py --split validation --out runs/check_base
```

**About the parser.** All accuracies in this README, the report and the notebook use the strict parser in `src/common.py`: an answer counts only when the response's last line is `FINAL: <integer>`. For five of our first runs (B00, B00m, B01, B01s1 and L01), the `validation_summary.json` files were written by an earlier, lenient parser that took the last `FINAL:` anywhere in the response. Under that parser B01 looks like 93%, because it learned to write a guessed `FINAL: n` first and its working after it. `src/compare.py`, `report/make_report_data.py` and the notebook all re-parse the saved completions with the strict parser.

The script picks CUDA, then Apple MPS, then CPU. It runs in bf16 on GPUs that support it, and in float32 otherwise. On the Mac, float32 reproduced the A100's validation completions for E02 word for word.

## Training (GPU)

Every run is one call to `src/train_grpo.py`. At the end, each run scores the validation set (and the training set with `--eval-train`), then writes the test predictions and `submission.csv`. The defaults are the starter configuration:

- LoRA rank 8, alpha 16 and dropout 0.05 on `q_proj` and `v_proj` in all 24 layers;
- the starter reward (1 for a correct answer, 0.1 for a well-formed wrong one, 0 otherwise);
- 4 completions per question at temperature 1 and 64 completion tokens;
- a KL penalty of beta 0.04;
- learning rate 5e-5 with a cosine schedule and 10 warm-up steps, AdamW, 16 completions per step;
- seed 0.

```bash
# supplied GRPO baseline (B01): starter prompt, 1 epoch = 450 steps
python src/train_grpo.py --out runs/B01_starter

# final model E02: prompt v3, 2 epochs = 900 steps, seed 0
#   37.7 minutes on an A100 40GB that two other runs shared at the same time
python src/train_grpo.py --out runs/E02_v3_2ep --prompt v3 --epochs 2 --eval-train

# second pick X04: E02 trained 1 more epoch with groups of 8, batch 32 and N*N-N questions 4x as often
#   675 steps, 49.6 minutes alone on an L4
python src/train_grpo.py --out runs/X04_E02_g8_ms4 --init-adapter runs/E02_v3_2ep/adapter \
    --prompt v3 --epochs 1 --num-gen 8 --batch 32 --oversample mulsub=4 --eval-train \
    --eval-questions fresh/F01_s1.csv

# quick check that everything runs (CPU or Mac)
python src/train_grpo.py --out runs/_smoke --limit 8 --max-steps 2 --eval-limit 12
```

Running the same command again resumes from the last checkpoint (every 50 steps). `python src/train_grpo.py --help` lists every option: the LoRA rank, alpha and targets, the reward (`--reward`), the prompt (`--prompt`, defined in `src/common.py`), the group size, temperature, KL penalty, loss type, learning rate, batch, epochs and oversampling. The arguments of every other run in the report are in its `runs/<id>/config.json` and in [`hpc/queue.txt`](hpc/queue.txt).

GRPO sampling is not bit-for-bit deterministic on GPUs, so a retrained model can differ from ours by a question or two. Three seeds of E02's recipe scored 99.33, 98.67 and 99.33 on validation.

## Comparing runs and the fresh evaluation set

```bash
# accuracy by difficulty and template, fixes and breaks against a reference, reward curve, share of no-signal groups
python src/compare.py runs/E02_v3_2ep runs/X04_E02_g8_ms4 runs/B01_starter --ref runs/E02_v3_2ep --errors 3
```

`compare.py` works from the saved completions, so it needs no GPU. A difference between two runs counts only when fixes minus breaks is larger than 2√(fixes + breaks).

Validation has only 50 questions per template, so we also built a large fresh set, `fresh/F01_s1.csv`. It holds 4,400 questions, 3,000 of them `N * N - N`, drawn with the same generator as the provided data and sharing no question with any provided split. It was built with `src/make_fresh.py --seed 1 --per-template 300 --count mulsub=3000 --count mul=200 --exclude-fresh --out fresh/F01_s1.csv`. **It was used only to evaluate finished models, never for training or tuning**, because the rules forbid training on generated problems. Score a model on it with `python src/evaluate.py --adapter <adapter> --questions fresh/F01_s1.csv --out runs/_fresh/<id>`.

## Code layout

```
src/common.py       prompts (v1 to v8), the starter answer parser, rewards, data loading, LoRA parameter count
src/train_grpo.py   GRPO training of a LoRA adapter (TRL GRPOTrainer), then evaluation and submission.csv
src/evaluate.py     the exact inference script: greedy, 128 new tokens, strict parser; writes submission.csv
src/compare.py      run-against-run comparison from saved completions
src/make_fresh.py   fresh labelled questions for evaluation only
src/probe_check.py  probes of the base model's behaviour under different prompts (session 8, not part of the final method)
hpc/                NYU HPC scripts: several runs at once on one A100 (submit.sh, pack.sh, queue.txt)
colab/              the Colab notebook that ran X01 to X04 with the same scripts
report/             the report, its data script and plot data
runs/<id>/          one folder per run (ids as in strategies.md and the report)
```

## Hardware and training time

The runs in the report trained on an NVIDIA A100-SXM4 40GB (NYU HPC), mostly three or four runs at a time on one GPU, so the recorded times are longer than a run alone would take. B01 took 22.2 minutes with 4 runs sharing the GPU, and E02 took 37.7 minutes with 3. X01 to X04 ran on Colab, X04 alone on an L4 in 49.6 minutes. Inference for the notebook and the fresh set ran on a MacBook (Apple MPS).

## Use of AI

We used Claude (Anthropic) as a coding assistant to write and debug the scripts in `src/` and `hpc/`, to analyse results and to draft the report. Every result was produced by running the code, and we checked the numbers against the saved runs. The report's "Use of AI" section gives the details, including two of Claude's mistakes that we caught.
