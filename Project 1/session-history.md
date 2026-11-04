# Session history

This is the running log of the project. Each session appends what was done, what worked, what didn't, and by how much, so that a later session can pick up the context by reading it top to bottom. The newest session is at the bottom. Detailed scores live in `strategies.md`; this log explains them.

## Session 1, 2026-11-01: setup, rules, data audit and pipeline

**Rules and the board.** The rules came from the Kaggle CLI (`kaggle competitions pages --content`), because WebFetch got a 404 from the page. The model must be a residual CNN with at most 5M trainable parameters, trained from scratch on the provided 50k images. Distillation is allowed from teachers trained the same way, and those teachers can be any size. The 2,000 test images split evenly into public and private halves, there are 5 submissions a day, and Kaggle closes on 2026-11-07 at 04:59 UTC. The public top was 0.914 among 36 teams, which is low for CIFAR-10 and was the first sign that the test images are shifted.

**Data audit.** The training set is standard CIFAR-10 train, with 5,000 images per class and float64 channel means of 0.4914, 0.4822 and 0.4465. The test images are brighter (0.513, 0.498, 0.461) and higher in contrast (std 0.265 against 0.247), and none of them is a near-duplicate of a training image, so the test set looks like a newly collected CIFAR-style set. For that reason the plan ranks ideas on held-out CIFAR data and uses the public board only to check that a gain survives the shift. One false alarm cost a few minutes: a float32 mean over 150M values came out as 0.328, which looked like a changed training set until the float64 recomputation fixed it. Image statistics should always be computed in float64.

**Pipeline.** `src/pack_data.py` packs the PNGs into one 147 MB `.npz`. `src/models.py` holds a configurable ResNet: the main candidates are `r18w42` (4.81M), `wrn28_w58` (4.80M), `wrn22_4` (4.30M) and `r10w96` (2.76M), and `_T` teachers go up to 36M. `src/train.py` trains with a fixed stratified held-out split and supports TrivialAugment, cutout, mixup and CutMix, label smoothing, EMA, SAM and distillation, saving flip-TTA logits and resuming from `last.pt`. `src/predict.py` writes a checked submission and refuses any model or ensemble over 5M parameters. All of it passed a smoke test on the Mac's MPS backend, covering SAM, EMA, mixing, distillation, resuming and the over-limit refusal. The test caught one bug, where the saved RNG state was loaded onto the GPU device and broke resuming, and it has been fixed.

**Compute.** Omen was offline in Tailscale (last seen 20 hours earlier), the Torch login only resolves on the NYU VPN, and Lightning AI and Colab are out of credits. That leaves Omen, driven by `scripts/omen.sh`, and NYU HPC through interactive OOD Jupyter only (no sbatch), driven by `hpc/cifar_hpc.ipynb` from `hpc/make_bundle.sh`.

**Next.** Once a GPU is up, run E01 (baseline) and E02 (strong recipe) to get the first submission and the first held-out vs public pair, then start the 36M teacher early, because distillation (E07) is the largest expected gain and the teacher takes the longest to train.

**Later the same day: short HPC sessions.** The user can usually get only 2 to 3 hour GPU sessions on OOD, so the queue now spans several sessions. Checkpoints are written every 2 epochs (down from 5), every finished run is packed on its own as `results/<run>.tar.gz` so it can be downloaded mid-queue, and each epoch line prints `eta_min`. The plan is to keep the short student runs on HPC and move the long 36M teacher to Omen, where it can run unattended overnight, as soon as Omen is back online.

## Session 2, 2026-11-01 (evening): first HPC results

**What ran.** The user ran the original notebook's six-run queue in one HPC session of under 3 hours, so the newer bundle was not needed. The GPU was fast: about 9 s per epoch for `wrn28_w58` and 11 s for the 36M teacher, which comes to about 30 minutes per 200-epoch student and 38 minutes for the teacher. The results archive is kept in `hpc/results/`, and the runs are unpacked in `runs/`.

**What worked.** The strong recipe (TrivialAugment, cutout, label smoothing 0.1 and EMA) lifted the ResNet-18 layout from 95.84 to 96.60, which is +0.76 against a bar of +0.4. The WRN-28 layout at the same size (`wrn28_w58`, 4.81M) then reached 97.06, another +0.46 against a bar of +0.3, and it is the current best legal model. `wrn22_4` came close at 96.96 with only 4.30M parameters. The 36M teacher reached 97.60.

**What didn't.** `r10w96` (2.76M, one block per stage) fell to 94.90, so shallow and very wide is clearly worse. Averaging the teacher with the students gave nothing over the teacher alone. EMA mattered most early on and was worth almost nothing by epoch 200, so it is cheap insurance and not a source of gains.

**What the numbers say about the test.** Students agree with the teacher on 97.6% of held-out images but only on 94.2% of test images, and their mean confidence drops from 0.887 to 0.852, so the shift is real and costs every model a few points. Cat and dog confusions are 29% of the held-out errors.

**Next.** Three submission files are ready (E01, E02, E03a), which will give three held-out vs public pairs to check that validation tracks the board. They are waiting for the user's go-ahead. The session 2 queue (16 KB code bundle; data and session 1 runs are already on the cluster) runs distillation from T01 (E07a), SAM (E04), 400 epochs (E05) and a second, SAM-trained teacher (T02), each one change from E03a.

**First leaderboard scores (2026-11-01 22:58 UTC, with the user's go-ahead).** E01 scored 0.853, E02 0.875 and E03a 0.880 on the public board, against held-out scores of 95.84, 96.60 and 97.06. The order matches, so held-out is safe for ranking ideas. The level is about 9 points below held-out, larger than the 5 points assumed, and that gap is now the largest bucket. A shift test on held-out data showed that the measured brightness and contrast change costs nothing and that sharpening costs about 1 point at most. There are no JPEG artifacts, so the gap comes from harder, re-collected images and not from processing. A rough probit fit through the three points says a public score of 0.914 needs about 98.3 held-out, which is 1.2 points above the current best. The likely route is distillation, SAM, longer training and training on all 50k images, all of which are queued or planned. Two submissions remain until the reset at 00:00 UTC.

## Session 3, 2026-11-02: session 2 results and a new distillation plan

**What ran.** The session 2 queue finished on HPC: distillation from T01 (E07a), SAM (E04), 400 epochs (E05) and a second teacher trained with SAM (T02). The archives are in `hpc/results/` and unpacked in `runs/`.

**What didn't work.** None of the student changes cleared its bar. Plain distillation from T01 gave 97.10 (+0.04), SAM on the student gave 96.94 (−0.12), and 400 epochs gave 97.24 (+0.18, just under the +0.2 bar). An image-by-image comparison with E03a shows all three are within noise, since each fixes and breaks a similar number of images (43/41, 46/52 and 54/45). The student seems to have plateaued at about 97.1 to 97.2 with this recipe. SAM did help the big teacher a little (T02 reached 97.68 against T01's 97.60), and the two teachers together reach 97.90.

**Why distillation probably failed.** The teacher was trained with label smoothing, which is known to strip out the class-similarity information distillation relies on. On top of that, T=4 flattened its outputs and the teacher was only 0.5 points ahead. The code itself is correct, because the teacher sees exactly the augmented image the student sees.

**What changes.** Session 3 tests function matching (Beyer et al. 2022): a KD-only loss at T=1 against the T01+T02 ensemble, on mixup and CutMix inputs (E07b), the same without mixing (E07c), and a third teacher without label smoothing (T03). If E07b works, the next step is longer runs, since that method is known to keep improving with training length, and then a final run on all 50k images.

**Error budget.** Cat and dog images are about 45% of the student's held-out errors (61 to 69 of about 145), which makes them the largest bucket. A stronger teacher is the main tool aimed at it.

**A note on the leaderboard.** Matching 0.914 on the fitted line would take about 98.3 held-out, which is beyond any 5M CIFAR model we know of. The teams at the top have probably submitted many times, and the maximum of many noisy public scores (±0.009 each) drifts upward, so their private scores are likely lower than their public ones. Our aim is still the highest held-out accuracy, not chasing the public number.

## Session 4, 2026-11-03: Omen back online, E06, and the shared GitHub repo

**Omen.** The Omen box came back, and Tailscale is far faster than before (the 147 MB pack went over in about 10 s). `torch.compile` failed at first because Triton could not build its C helper without the Python headers, so `python3.12-dev` was installed with apt. A 200-epoch `wrn28_w58` run takes about an hour there (17 s per epoch), so Omen handles one student per hour alongside HPC.

**E06 (mixup and CutMix without distillation) was rejected.** It reached 96.80, 0.26 below E03a, fixing 49 held-out images and breaking 62. Its mean confidence on held-out fell to 0.75 (0.89 for E05), and its cat/dog errors rose to 76, so mixing on every batch on top of label smoothing makes the student too soft at 200 epochs. This matters for the function-matching runs on HPC: if E07b (with mixing) beats E07c (without), the gain comes from the teachers' soft targets on mixed images and not from the mixing itself.

**Fallback final.** F01 trains the E05 recipe (400 epochs) on all 50k images on Omen, so a solid submission exists whatever distillation does. It has no held-out score of its own, and E05's 97.24 stands in for it.

**Shared repo.** The project is now in the private GitHub repo `LaxmanSRawat/CS-GY-6953` so a teammate can contribute. `.gitignore` keeps out `.env`, `.venv`, `hw1/`, `hw2/`, `data.zip`, the packed `.npz`, model weights and HPC archives; the raw `data/` folder, the code, run logs and logits are committed. Omen-specific notes moved to `CLAUDE.local.md` files and `scripts/omen.sh` is ignored, because the teammate has no access to Omen.

**HPC.** The user started a 3-hour OOD session for the session 3 queue (E07b, T03, E07c).

**Shift TTA (E12) adopted.** Averaging over a flip and 13 small shifts (up to 2 px, reflect-padded) instead of the flip alone added +0.20 to E03a, +0.10 to E05 (97.38) and +0.04 to T02 on held-out. Each gain alone is within noise, but the sign was positive for every model and the method costs nothing at training time, so final submissions use it: `python src/tta.py runs/<run>` writes `*_logits_shift.npy`, and `python src/predict.py runs/<run> --tta shift --tag ...` reads them. It takes about 2.5 minutes per student on the Mac.

**Session 3 results from HPC (evening).** Function matching from the T01+T02 pair with mixing (E07b) reached 97.22, and without mixing (E07c) 97.14, so on held-out both sit inside noise of E03a and E05 (E07b fixes 50 and breaks 42 against E03a). The test images tell a different story: E07b agrees with the teacher pair on 96.1% of them, against 94.5% for E03a, 94.2% for E05 and 94.6% for E07c, and its cat/dog errors fell to 56 from 61 to 65. Mixing is what carries the teachers' behaviour onto the shifted test images, which is the claim of Beyer et al., and that is exactly the gap that held-out cannot see. A public score for E07b answers whether it pays off, so its submission file is ready (`submissions/S_E07b_funmatch`). The teacher trained without label smoothing (T03) is the best single teacher at 97.72, with only 49 cat/dog errors, and the three teachers together reach 98.00.

**Next runs.** F01 (fallback, all 50k, 400 epochs) finished on Omen. Omen now runs E07d, function matching from all three teachers for 600 epochs on the held-out split, at about 70 s per epoch (about 12 hours, done around 10:45 UTC on 2026-11-04). The HPC queue gained F02, the same recipe on all 50k images, which takes about 3 hours on HPC and is the final candidate if E07d and the public score of E07b hold up.

**E07d moved to HPC.** Omen's fans run at full speed under this load and 12 hours would run through the night, so E07d was stopped after one epoch and put first in the HPC queue, ahead of F02. Omen suits short daytime runs; distillation from three 36M teachers belongs on HPC, where it takes about 16 s per epoch. If a 3-hour session ends before E07d does, Run All in the next session resumes it.

**E07b on the public board: 0.892, the team's new best (+0.012 over E03a's 0.880).** E07b and E03a disagree on 106 of the 2,000 test images, so about 53 fall in the public half, and E07b wins about 12 more of them than it loses. That alone is suggestive rather than certain (a sign test gives roughly p = 0.1). It is also what the test-agreement numbers predicted, though, and it sits 0.8 above the fitted line's 0.884 for a held-out score of 97.22. So function matching with mixing is adopted, and held-out understates its value because its gain is concentrated on the shifted images. Two things follow. E07d (three teachers, 600 epochs) and F02 are the right next runs. For distilled students, the public score should also be read against the teachers' test agreement, not only against held-out. The leaderboard's top two (1.000 and 0.972) look like test-label lookups; below them the top is 0.914, and the 10th place is 0.908. A teammate also submits from the shared daily quota (two submissions on 2026-11-03), so submissions need coordinating.

## Session 5, 2026-11-04: E07d, the first big held-out gain

**E07d (function matching from all three teachers, 600 epochs) reached 97.80 held-out**, +0.74 over E03a with 64 fixes against 27 breaks, which is far outside noise, and +0.58 over E07b. The student now matches a single 36M teacher (T02 97.68, T03 97.72) with 4.8M parameters. Cat/dog errors fell to 51 (E03a 61) and test agreement with the three-teacher ensemble rose to 96.9% (E03a 94.5%, E07b 96.1%). Two things changed from E07b (a third teacher and three times the epochs), so the gain can't be split between them; the curve (96.76 at epoch 370, 97.48 at 490, 97.80 from 550) says training length matters a lot, as Beyer et al. report.

**Shift TTA does not help a distilled student.** E07d gives 97.76 with shift TTA against 97.80 with the flip alone, so TTA is now checked per model and E07d uses the flip.

**Next.** The HPC queue now runs E07e (the same recipe at 1200 epochs, about 5.3 h over two sessions) before F02 (600 epochs on all 50k). E07d is already a valid final, so E07e is upside and not a requirement. The E07d submission is ready and waits for the user's go-ahead.

**E07d on the public board: 0.895 (2026-11-04 04:55 UTC), the team's best, but only +0.003 over E07b.** E07d and E07b disagree on 71 of the 2,000 test images, about 35 of them in the public half, so a single public score cannot resolve a difference of this size (the paired standard error is about 0.006). The held-out gain of +0.58 is far outside noise, so E07d stays the best model and the private half is the one that counts; the public number is not a reason to doubt it. Still, the shifted test images gain much less than held-out, which suggests the ceiling is now the teachers' own accuracy on those images rather than how well the student copies them. Teachers that are more robust to harder images would be the next lever if time allows. Leaderboard at the time: 0.915 at the top of the plausible scores (the two above it, 1.000 and 0.972, look like label lookups), with 0.907 to 0.910 filling places 4 to 13.

**Handoff at the end of session 5 (2026-11-04, about 05:00 UTC).**
- Best model: E07d, 97.80 held-out and 0.895 public (`submissions/S_E07d_fm3_600ep`, flip TTA). It is the default final if nothing beats it on held-out.
- Fallbacks: E07b (0.892 public), and F01 (E05 recipe on all 50k, finished, not submitted).
- HPC queue in the current bundle: E07e (E07d at 1200 epochs, about 5.3 h over two sessions), then F02 (E07d recipe on all 50k, about 3 h). Unpack each result from `hpc/results/` into `runs/`, compare with E07d by fixes and breaks, and check shift TTA per model before using it.
- Omen is idle; only short daytime runs there (fans), and three-teacher distillation is too slow on it (70 s per epoch).
- Next idea if time allows: teachers that hold up better on harder images, since the student already copies the current teachers on 96.9% of the test images.
- Submissions: the team's 5 per day are shared with a teammate; check `kaggle competitions submissions` first. Kaggle closes 2026-11-07 04:59 UTC, and final selections must be made by hand on Kaggle (pick E07d or a better held-out model; never an over-limit teacher).
- The GitHub repo and report still need a README with reproduction steps and citations (Beyer et al. 2022, Müller et al. 2019, Zagoruyko and Komodakis 2016, Müller and Hutter 2021, Foret et al. 2021).
