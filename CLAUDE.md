# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

Team coursework for **CS-GY-6953 (Deep Learning)** at NYU, Fall 2026. Each assignment has its own folder:

| Folder | Content | Status |
|--------|---------|--------|
| [Project 1/](Project%201/CLAUDE.md) | Kaggle "CIFAR-10 ResNet Architecture Challenge" (at most 5M parameters, trained from scratch) | Done (Kaggle closed 2026-11-07) |
| [Project 2/](Project%202/CLAUDE.md) | Kaggle `nyu-dl-f26-project-2`: arithmetic reasoning with LoRA and GRPO on a frozen Qwen2.5-0.5B-Instruct (at most 1M trainable parameters) | Done (Kaggle closed 2026-12-13; report due 2026-12-15) |
| [Project 3/](Project%203/CLAUDE.md) | Open-ended project: a NeDO-style learned optimizer, trained self-supervised, for liquid crystal energy minimisation (report due 2026-12-22) | **Active** |

When a request doesn't name a project, assume the one marked **Active**, and read its own `CLAUDE.md` first, because it holds the rules, the workflow and the compute setup. Personal notes that are not shared with the team live in `CLAUDE.local.md` files, which git ignores.

## Project files and the `--conclude` command

Every project folder keeps three files, which a new session reads before doing anything:

- `CLAUDE.md`: the rules, the current state (best model, submissions, what is running), the code layout and the compute workflow.
- `strategies.md`: every idea, with its expected gain and reject bar written **before** it runs and its results afterwards ("Tried"), then "Where things stand" and the next experiments ("Planned").
- `session-history.md`: the running log, one section per session: what ran, the results with numbers, what worked and what didn't, decisions, submissions, and what is open at the end.

**When the user sends `--conclude`** (alone or with a note), close the session in the active project:

1. Append a section to `session-history.md` for everything since the last entry: what ran (job ids, lanes, minutes), results with numbers, what worked, what didn't and why, decisions and submissions (with Kaggle refs), problems hit and their fixes, and what is open or running.
2. Update `strategies.md` if any result, decision or plan changed: move finished ideas from "Planned" to "Tried" with their scores and verdicts, give new ideas a bar before they run, and rewrite "Where things stand" and the leaderboard line.
3. Update the project's `CLAUDE.md` only where its current state, rules, commands or workflow changed.
4. Reply with a short list of what was written. Do not commit or push unless the user asks.

## Environment

- Each teammate keeps their own Python environment in `.venv/` at the repo root (ignored by git): Python 3.12 or newer with `pip install torch torchvision numpy pandas kaggle`, plus `pip install -r "Project 2/requirements.txt"` for Project 2 and `pip install -r "Project 3/requirements.txt"` for Project 3 (PyTorch 2.9 or newer for Muon). Use `.venv/bin/python` from any folder.
- Secrets such as `KAGGLE_API_TOKEN` go in `.env` at the repo root, which git ignores. Never print, copy or commit its values. The Kaggle CLI authenticates through `~/.kaggle/access_token` (or `kaggle.json`).
- A laptop is for smoke tests only. Real training runs on a GPU, usually NYU HPC through OOD Jupyter sessions with several runs sharing one A100; each project's `CLAUDE.md` says which machine it uses and how (`Project 2/CLAUDE.md` has the current HPC workflow). If a project has not decided, ask before setting up compute.
- `.gitignore` lists what never goes to GitHub: secrets, environments, other courses' homework, the data zip, the packed `.npz`, model weights and HPC archives. Check it before adding large files, since GitHub refuses any file over 100 MB.
