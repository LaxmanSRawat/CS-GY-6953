# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

Team coursework for **CS-GY-6953 (Deep Learning)** at NYU, Fall 2026. Each assignment has its own folder:

| Folder | Content | Status |
|--------|---------|--------|
| [Project 1/](Project%201/CLAUDE.md) | Kaggle "CIFAR-10 ResNet Architecture Challenge" (at most 5M parameters, trained from scratch) | Done (Kaggle closed 2026-11-07) |
| [Project 2/](Project%202/CLAUDE.md) | Kaggle `nyu-dl-f26-project-2`: arithmetic reasoning with LoRA and GRPO on a frozen Qwen2.5-0.5B-Instruct (at most 1M trainable parameters) | **Active** |

When a request doesn't name a project, assume the one marked **Active**, and read its own `CLAUDE.md` first, because it holds the rules, the workflow and the compute setup. Personal notes that are not shared with the team live in `CLAUDE.local.md` files, which git ignores.

## Environment

- Each teammate keeps their own Python environment in `.venv/` at the repo root (ignored by git): Python 3.12 or newer with `pip install torch torchvision numpy pandas kaggle`, plus `pip install -r "Project 2/requirements.txt"` for Project 2. Use `.venv/bin/python` from any folder.
- Secrets such as `KAGGLE_API_TOKEN` go in `.env` at the repo root, which git ignores. Never print, copy or commit its values. The Kaggle CLI authenticates through `~/.kaggle/access_token` (or `kaggle.json`).
- A laptop is for smoke tests only. Real training runs on a GPU, for example NYU HPC through interactive OOD Jupyter sessions; see `Project 1/CLAUDE.md`.
- `.gitignore` lists what never goes to GitHub: secrets, environments, other courses' homework, the data zip, the packed `.npz`, model weights and HPC archives. Check it before adding large files, since GitHub refuses any file over 100 MB.
