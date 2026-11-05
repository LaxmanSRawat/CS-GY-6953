# CLAUDE.md - Project 1: CIFAR-10 ResNet Architecture Challenge

**Competition**: [cifar-10-res-net-architecture-challenge-dl](https://www.kaggle.com/competitions/cifar-10-res-net-architecture-challenge-dl) (Kaggle CLI slug is the same; it is set as the CLI default)
**Deadline**: Kaggle closes **2026-11-07 04:59 UTC** (Friday, November 6, 11:59 PM ET). The report and GitHub deadlines are "to be announced".
**Goal**: the top of the private leaderboard, not a decent score. On 2026-11-01 the public top was 0.914 among 36 teams.

**Read before working**:
- [strategies.md](strategies.md): every idea to try and every idea tried, with its bar, held-out score and public score
- [session-history.md](session-history.md): the running log of what worked, what didn't and by how much; append to it at the end of every session and whenever a result comes in
- [CV Competition Playbook](https://claude.ai/artifact/DuFh95VwEd1HrXoxBB6GwN): the user's order of work (read it with the Artifact tool, `action: "read"`). In short: audit the data, build validation that tracks the test, set a bar before every experiment, change one thing at a time, and log rejected ideas as well as adopted ones.

## Rules that constrain every decision

- **At most 5,000,000 trainable parameters** in the final model, counting the head. An ensemble counts the sum of its members. `train.py` refuses to build an over-limit model unless `--allow-over-limit` is passed, which is only for distillation teachers, and `predict.py` refuses an over-limit submission.
- The model must be a CNN with residual connections. Pre-activation blocks, wide layouts and custom blocks are allowed.
- **Training from scratch on the provided 50k training images only**: no pretrained weights, no external data (no CIFAR-10 test set, CIFAR-100, CIFAR-10.1/10.2 or ImageNet). Knowledge distillation is allowed only from teachers trained from scratch on the same data, and those teachers may be any size.
- The 2,000 test images must not be used for training, fine-tuning, validation or model selection, so no pseudo-labelling and no test-time BN adaptation. Never look up or infer their labels externally. Statistics of the unlabelled test images were compared with training once, for the data audit, and that is all.
- 5 submissions per day per team, and the public leaderboard is 50% of the test (1,000 images), so a single public score has a standard error of about 0.009. Differences below about 1.5 points on the public board are noise; rank ideas on held-out data.
- The final deliverables are a GitHub repository that reproduces the submission (architecture, training code, configuration, parameter count, instructions, citations) and a report.

## Data facts (from the audit on 2026-11-01)

- `data/train_labels.csv` has 50,000 images (5,000 per class) and `data/test.csv` has 2,000. All are 32x32 RGB PNGs, packed by `src/pack_data.py` into `data/cifar_pack.npz` (147 MB; `x_train`, `y_train`, `x_test`, `test_id`).
- The training set is standard CIFAR-10 train: the float64 channel means are 0.4914, 0.4822 and 0.4465. Compute image statistics in float64, because a float32 mean over 150M values came out as 0.328 and briefly looked like a data change.
- The test set is shifted: it is brighter (0.513, 0.498, 0.461) and higher in contrast (std 0.265 against 0.247), and no test image is a near-duplicate of a training image. It behaves like a newly collected CIFAR-style test set, which is why public scores sit about 9 points below held-out for the same model (see `strategies.md`). Gains on held-out carry over in ranking but shrink somewhat in size.
- The repo holds the raw files in `data/` (CSVs and PNGs). Build the pack once after cloning with `../.venv/bin/python src/pack_data.py`; the `.npz` is too large for GitHub and is ignored.

## Code layout and commands

All commands run from `Project 1/`, with `../.venv/bin/python` locally.

- `src/models.py`: one configurable `ResNet` (pre-activation or post-activation blocks, any widths, depths, strides and kernel size) plus `wrn()`. Architectures are registered by name in `ARCHS`; names ending in `_T` are over the limit and exist only as teachers. `python src/models.py` prints every parameter count.
- `src/train.py`: a single run. It uses the fixed stratified held-out split (`--val 5000`, seed 0, shared by every run so scores are comparable), or `--val 0` to train on all 50k for a final model. Options cover augmentation (`--aug basic|ta|ra|aa`, `--cutout`), `--mix`, `--ls`, `--ema`, `--sam`, `--teacher ... --kd`, bf16 autocast, channels-last and `torch.compile` on CUDA. A run directory gets `config.json`, `log.jsonl`, `last.pt` (resume point every `--ckpt-every` epochs), `model.pt` (EMA weights when EMA is on), flip-TTA `val_logits.npy` and `test_logits.npy`, and `summary.json`. Re-running the same command resumes.
- `src/compare.py runs/<run> [...] [--ref runs/<ref>]`: judges finished runs from their saved logits in a few seconds (held-out, fixes and breaks against the reference, which defaults to E07d, cat/dog errors, test agreement with the three teachers, and the held-out curve); `--ensemble` prints the held-out accuracy of several runs averaged. Use it on every result before it goes into `strategies.md`.
- `src/predict.py runs/<run> [...] --tag S01_x`: averages softmax over the runs, checks the format against `sample_submission.csv` and the parameter total, and writes `submissions/<tag>/submission.csv` and `meta.json`, then prints the `kaggle competitions submit` command.
- Smoke test on the Mac (MPS, about a minute): `../.venv/bin/python src/train.py --arch r18w42 --epochs 2 --subset 1024 --val 1000 --workers 2 --out runs/_smoke`, then delete `runs/_smoke`.
- Kaggle: `../.venv/bin/kaggle competitions submissions`, `... leaderboard -s`, `... submission-limits`. Submit only after a held-out check and only with the user's go-ahead, and record every submission in `strategies.md`.

## Compute

Runs from any GPU machine land in `runs/<name>/`, and every run uses the same held-out split, so results from different machines and teammates are directly comparable. Copy finished runs into `runs/` without `last.pt`.

- **NYU HPC** (OOD, **interactive Jupyter only, no sbatch**): `bash hpc/make_bundle.sh [--data]` builds `hpc/cifar_hpc_bundle.zip`, which the user uploads through the OOD file browser and unzips to `~/cifar-resnet`. `cifar_hpc.ipynb` (generated by `hpc/make_notebook.py`; edit `RUNS` there) creates a venv on scratch once, runs a queue of `train.py` commands that skip finished runs and resume unfinished ones, and packs each finished run as `~/cifar-resnet/results/<run>.tar.gz` for download; unpack those into `runs/`. The user can usually get only 2 to 3 hour sessions, so a queue spans several sessions (Run All each time; checkpoints every 2 epochs, so at most 2 epochs are lost). Idle GPU sessions are reclaimed after about 20 minutes, so the queue starts straight after setup. The user's previous course used OOD on the Cloud Bursting cluster with the Slurm account `cs_gy_6923-2026fa` and the `g2-standard-12` (L4) and `c12m85-a100-1` (A100) partitions (`../CS-GY-6643/Project 3/Q4/hpc/`); the same account `cs_gy_6923-2026fa` with partition `c12m85-a100-1` was accepted for this course on 2026-11-04. `ssh torch` (the Torch cluster login) resolves only on the NYU VPN.
