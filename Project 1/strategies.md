# Strategies

This file holds every approach we plan to try and every approach already tried, together with what it did to the held-out score and the public leaderboard. Each idea gets its expected gain and a reject line before it runs, as the playbook asks, so that a result can't argue its way in afterwards.

**How to read the scores.** "Held-out" is flip-TTA accuracy on the fixed 5,000-image stratified split of the training data (`val_split`, seed 0), whose standard error is about 0.003 near 96%. "Public" is the Kaggle public leaderboard, scored on 1,000 shifted test images, whose standard error is about 0.009. The test images are harder, newly collected examples and sit about 9 points lower for the same model (see the shift diagnosis below), so held-out ranks the ideas and the public board checks that a gain survives the shift. Gains are in accuracy points (0.5 means +0.5%).

**Leaderboard on 2026-11-01**: the public top was 0.914, the 10th place was 0.900, and 36 teams had entered.

**Leaderboard on 2026-11-03 23:00 UTC**: the top two show 1.000 and 0.972, which no from-scratch 5M model can reach on these images, so they almost certainly used test labels and should not count. Below them the board reads 0.914, 0.912, 0.910, 0.910, 0.909 and 0.909, and the 10th place is 0.908. Our team's best is 0.892 (E07b). The team's 5 daily submissions are shared, and a teammate also submits (E7 and E8 on 2026-11-03, at 0.847 and 0.872), so plan submissions together.

## Tried

All session 1 runs used 200 epochs on HPC (2026-11-01, about 2.6 GPU-hours in total). "STRONG" means TrivialAugment, cutout 0.5, label smoothing 0.1 and EMA 0.999.

| ID | Change (one at a time) | Expected gain | Reject if below | Held-out | Public | Decision |
|----|------------------------|---------------|-----------------|----------|--------|----------|
| E01 | Baseline `r18w42` (4.81M), crop, flip and cutout | reference | valid file | 95.84 | 0.853 | reference |
| E02 | E01 + STRONG | +0.6 to +1.0 | +0.4 | 96.60 (+0.76) | 0.875 | **adopted** |
| E03a | E02 with `wrn28_w58` (4.81M) | +0.2 to +0.5 | +0.3 | **97.06** (+0.46) | **0.880** | **adopted**, current best |
| E03b | E02 with `wrn22_4` (4.30M) | +0.2 to +0.5 | +0.3 | 96.96 (+0.36) | | close second; 0.5M parameters to spare |
| E03c | E02 with `r10w96` (2.76M) | +0.2 to +0.5 | +0.3 | 94.90 (−1.70) | | rejected: too shallow |
| T01 | Teacher `wrn28_10_T` (36.5M) + STRONG | about 97.5 | — | 97.60 | not submitted (over the limit) | teacher for E07 |
| E07a | E03a + KD from T01 (weight 0.9, T=4) | +0.5 to +1.0 | +0.4 | 97.10 (+0.04; fixes 43, breaks 41) | | rejected: KD as set up adds nothing |
| E04 | E03a + SAM (rho 0.05) | +0.3 to +0.6 | +0.3 | 96.94 (−0.12; fixes 46, breaks 52) | | rejected for the student |
| E05 | E03a at 400 epochs | +0.2 to +0.5 | +0.2 | 97.24 (+0.18; fixes 54, breaks 45) | | just under the bar and within noise; kept as the default for long final runs |
| T02 | Teacher `wrn28_10_T` + STRONG + SAM, seed 1 | +0.1 over T01 | — | 97.68 | not submitted | teacher; T01+T02 ensemble = **97.90** |
| E06 | E03a + mixup/CutMix on every batch (`--mix both`, no unmixed tail), Omen | +0.2 to +0.4 | +0.2 | 96.80 (−0.26; fixes 49, breaks 62) | | rejected: mixing plus label smoothing over-softens the student (mean confidence 0.75 against 0.89) and costs cat/dog accuracy (76 errors against 61 to 69) |
| E12 | Shift TTA: flip plus 13 reflect-padded shifts of up to 2 px (`src/tta.py`, `predict.py --tta shift`) | +0.1 | +0.1 | E03a +0.20, E05 +0.10 (97.38), T02 +0.04, over flip only | | adopted for non-distilled students only: positive for E03a, E05 and T02, but −0.04 for the distilled E07d, so check it per model |
| F01 | E05 recipe (400 epochs) on all 50k (`--val 0`), Omen | +0.1 to +0.2 public over E05 | — | no held-out (stands in as E05's 97.24) | | finished 2026-11-03; fallback final in case distillation does not pay off |
| E07b | Function matching: KD only (`--kd 1`), T=1, teachers T01+T02 (97.90), mixup/CutMix seen by both | +0.3 to +0.6 | +0.3, fixes − breaks > 20 | 97.22 (+0.16; fixes 50, breaks 42) | **0.892** (+0.012 over E03a) | **adopted**, new best public. The held-out gain is noise, but test agreement with the teachers rose from 94.5% to 96.1% and the public score is 0.8 above the line's 0.884 for 97.22 held-out: function matching helps most on the shifted images |
| E07c | E07b without mixing | ablation | — | 97.14 (+0.08; fixes 53, breaks 49) | | test agreement only 94.6%, so the mixing is what transfers the teachers' behaviour to the shifted test images |
| T03 | Teacher `wrn28_10_T` + SAM, **no label smoothing**, seed 2 | +0.1 over T02 | — | **97.72** (cat/dog errors 49) | not submitted | best single teacher; T01+T02+T03 ensemble = **98.00** |
| E07d | E07b with all three teachers (98.00) and 600 epochs, HPC | +0.3 to +0.6 | +0.3 | **97.80** (+0.74 over E03a, fixes 64, breaks 27; +0.58 over E07b, fixes 50, breaks 21) | **0.895** (+0.003 over E07b, within public noise) | **adopted**, new best held-out. Cat/dog errors 51, test agreement with the three teachers 96.9%. Shift TTA gives 97.76, so it uses flip TTA only |
| E07e | E07d at 1200 epochs (only the length changes), first in the HPC queue (about 5.3 h, two or three sessions) | +0.1 to +0.3 | +0.2 over E07d (98.00), judged with `src/compare.py`; fixes − breaks against E07d must also be positive, and test agreement with the teachers must not fall below 96.9% | 97.70 (−0.10 against E07d; fixes 23, breaks 28) | not submitted | **rejected**: twice the epochs gives nothing. Test agreement stays at 96.9%, cat/dog errors are 54 (E07d 51), and the two disagree on only 59 test images. The training loss is lower (0.060 against 0.066), so the student fits the teachers more closely without generalising better: at 600 epochs it has already reached what these teachers can give a 4.8M model. E07d stays the final, and F02 keeps 600 epochs |
| T04 | Fourth teacher: T03's recipe (SAM, no label smoothing), seed 3, 200 epochs, HPC (about 73 min) | four-teacher ensemble above 98.00 | gate: the four-teacher ensemble must beat the three-teacher 98.00 on held-out, or E07f is skipped automatically | **97.90** alone, the best single teacher; four-teacher ensemble **98.06** (+0.06) | not submitted (over the limit) | gate passed, but only by 3 images, which is noise. The three- and four-teacher ensembles disagree on only 25 test images, so T04 barely changes what the student is asked to copy. In hindsight the gate should have required about +0.2, not any gain |
| E07f | E07d with four teachers (T01 to T04), 600 epochs, HPC (about 3.2 h) | +0.1 to +0.2 | +0.2 over E07d (98.00) with fixes − breaks positive, judged with `src/compare.py` | 97.72 (−0.08 against E07d; fixes 26, breaks 30) | not submitted | **rejected**. Cat/dog errors 58 (E07d 51), and its test agreement with the four teachers is 96.7%, below E07d's 97.3% with the same four teachers. Because the teacher signal hardly changed (25 test images), the 67 test images on which E07f and E07d differ are mostly run-to-run variance of the student. E07e (97.70) and E07f (97.72) both landed just under E07d, so the recipe's true level is probably about 97.75 and E07d's 97.80 is a slightly lucky draw. E07d stays the final |
| F02 | E07d recipe (three teachers) on all 50k, **running on HPC** after E07f (started once E07f finished) (about 3 h) | about 0 to +0.1 public | runs only if a session is left after E07f | | | moved behind T04 and E07f on 2026-11-04. Because the loss is KD-only (`--kd 1`), the extra 5,000 images add inputs to match the teachers on, not labels, so its expected gain is small and can't be measured; it serves as a second final pick |

Session 2 (HPC, 2026-11-02). "Fixes" and "breaks" count the held-out images a run gets right that E03a got wrong, and the reverse. A difference is only meaningful when the two counts differ by much more than their square root (about ±10 here), so every student result in session 2 is within noise of E03a: the student has plateaued at about 97.1 to 97.2 with this recipe.

**Held-out vs public (submitted 2026-11-01 22:58 UTC).** The public scores rank the three models in the same order as held-out, so held-out is a valid way to rank ideas. The level is about 9 points lower, though, not the 5 assumed at the start. A probit-space fit through the three points (slope 0.82, intercept −0.36; rough, since each public score carries ±0.009) predicts a public score of 0.896 for 97.6 held-out, 0.907 for 98.0, and 0.914 (today's top) at about 98.3.

**Why the gap is large (shift diagnosis).** Applying the measured brightness and contrast change to the held-out images costs E03a nothing (97.06 to 97.08), and even a strong 30% sharpening costs only about 1 point, while the test images are only about 5% sharper after contrast normalisation. There are no JPEG artifacts, and saturation and colourfulness are similar. The shift is therefore in the images themselves (harder, newly collected examples), not in their processing. The lever is to raise held-out accuracy, which moves the public score along the line, and to prefer changes that add information, such as distillation and more data, over changes that undo a processing step.

**Error budget of E03a** (147 held-out errors): dog→cat 26 and cat→dog 16 make up 29% of the errors, and no other pair is above 6. Dog has the highest per-class error at 6.8%, followed by cat at 5.4%. On held-out data E03a agrees with the teacher on 97.6% of images, but on the test images only on 94.2%, which is the shift measured in the audit. Averaging the teacher with students gives 97.58, no better than the teacher alone, so the extra models add nothing the teacher doesn't already know.

**Why E07a failed, and what replaces it.** The teacher was trained with label smoothing, which is known to erase the class-similarity information that distillation transfers (Müller et al. 2019), and T=4 flattened its outputs further. The teacher was also only 0.5 points better than the student. Session 3 therefore tests function matching (Beyer et al. 2022, "a good teacher is patient and consistent"): a KD-only loss at T=1 against the stronger T01+T02 ensemble (97.90), on mixup and CutMix inputs that the teachers see too (E07b), the same without mixing (E07c), and a third teacher trained without label smoothing (T03). Expected gain for E07b is +0.3 to +0.6 at 200 epochs, with more from longer runs; the bar is +0.3 with fixes minus breaks above about 20.

**Error budget after session 2.** Cat and dog images account for 61 to 69 of the roughly 145 held-out errors (about 45%) in every student run, and for 52 to 56 of the teachers' 116 to 120. That bucket shrinks with capacity and is where the teacher's soft labels should help most.

## Open for teammates (parallel work, updated 2026-11-04 after E07f)

T04 and E07f are finished and F02 is running on HPC, so please don't start F02 again. The case for more teachers is now much weaker than when this list was written. A fourth teacher of the same kind (T04, 97.90 alone) raised the ensemble by only 0.06 and changed its test predictions on just 25 images, and the student distilled from it (E07f) was no better than E07d. Two students trained on the same recipe also differ by about ±0.1 held-out from run to run, which is as large as anything a new teacher is likely to add. Only a teacher that is clearly *different* is still worth trying, so T05 (a different architecture) stays open, while T06 and T07 are on hold unless T05 shows that variety helps. A new teacher now has to raise the ensemble by about 0.2 (10 images), not just by any amount, before a 3.5 h student run is spent on it.

| ID | Experiment | Command (from `Project 1/`) | Cost (A100) | Bar |
|----|------------|-----------------------------|-------------|-----|
| T05 | A teacher with a different architecture for variety: `wrn16_8_T` (10.96M) with T03's recipe | `python src/train.py --arch wrn16_8_T --epochs 200 --aug ta --cutout 0.5 --ema 0.999 --sam 0.05 --allow-over-limit --seed 4 --out runs/T05_wrn16_8_sam05_ls0` | about 40 min | adding it must raise the held-out accuracy of the T01 to T04 ensemble (98.06) by about 0.2; run `python src/compare.py <teacher runs> --ensemble` with and without it |
| T06 | A teacher with a different augmentation for variety: T03's recipe with RandAugment | `python src/train.py --arch wrn28_10_T --epochs 200 --aug ra --cutout 0.5 --ema 0.999 --sam 0.05 --allow-over-limit --seed 5 --out runs/T06_wrn28_10_sam05_ls0_ra` | about 75 min | on hold; same bar as T05 |
| T07 | A longer teacher: T03's recipe at 400 epochs, which tests whether teacher length helps the way student length did up to 600 epochs | `python src/train.py --arch wrn28_10_T --epochs 400 --aug ta --cutout 0.5 --ema 0.999 --sam 0.05 --allow-over-limit --seed 6 --out runs/T07_wrn28_10_sam05_ls0_400ep` | about 2.5 h | on hold; above 97.90 (T04) on its own, and raises the ensemble by about 0.2 |

How to work alongside the HPC queue:

- **Keep the split.** Leave `--val` at its default of 5,000. The held-out split always uses seed 0 whatever `--seed` is, because `--seed` only changes the initialisation and the augmentation, so give each run a new name and a new `--seed` and every result stays comparable with every other.
- **Share results the usual way.** Push the run folder without `model.pt` or `last.pt`; git ignores both, and a 36M teacher's `model.pt` is about 146 MB, which is over GitHub's 100 MB limit. The logits alone are enough to check the ensemble. A teacher that clears its bar is used in a new student run, which needs its `model.pt` copied to the machine that trains the student (for example through Google Drive or the HPC file browser).
- **Mind the deadline.** A student distilled from five teachers takes about 3.5 to 4 h, and Kaggle closes 2026-11-07 04:59 UTC, so a new teacher is only useful if it is finished by the evening of 2026-11-05 ET.
- **Submissions.** The 5 daily submissions are shared, so run `kaggle competitions submissions` first and record every submission here.

## Planned, in priority order

The ranking is expected gain times the chance it works, divided by its cost, as in playbook step 6. The costs are A100-hours estimated for a 4.8M model at 200 epochs (about 0.5 h) and for the 36M teacher (about 2 h).

| ID | Idea | Why it should help | Expected gain | Bar to adopt | Cost |
|----|------|--------------------|---------------|--------------|------|
| E01 | Baseline: `r18w42` (PreAct ResNet-18 layout, 4.81M), 200 epochs, SGD with Nesterov, cosine, crop, flip and cutout | Gives the first valid submission and the first held-out vs public pair | reference, about 95.5 held-out | must be a valid submission | 0.5 h |
| E02 | Strong recipe on E01: TrivialAugment, label smoothing 0.1, EMA 0.999 | Standard modern CIFAR recipe; TrivialAugment's brightness and contrast ops also cover the measured test shift | +0.6 to +1.0 | +0.4 held-out | 0.5 h |
| E03 | Architecture sweep under E02: `wrn28_w58` (4.80M), `wrn22_4` (4.30M), `r10w96` (2.76M) | Wide ResNets spend parameters at higher resolution, which usually beats ResNet-18 at equal size on CIFAR | +0.2 to +0.5 for the best | +0.3 held-out over E02 | 1.5 h |
| E04 | SAM (rho 0.05) on the best E03 model | Flatter minima generalise better and are reported to help under distribution shift | +0.3 to +0.6 | +0.3 held-out | 2x the run |
| E05 | Longer training (400, then 800 epochs) | CIFAR models with heavy augmentation keep improving well past 200 epochs | +0.2 to +0.5 | +0.2 held-out | 2x to 4x |
| E06 | CutMix or mixup (with the last 10% of epochs unmixed) | Extra regularisation that pairs well with long training | +0.2 to +0.4 | +0.2 held-out | same |
| E07 | Distillation from a big from-scratch teacher (`wrn28_10_T`, 36M, TrivialAugment and SAM, about 97.5%), KD weight 0.9, T=4 | The teacher's soft labels carry similarity structure a 5M model can't learn alone; the rules allow it | +0.5 to +1.0 over the best non-KD student | +0.4 held-out | 4 h for the teacher |
| E08 | Distill from an ensemble of 2 to 3 teachers | An ensemble teacher is better calibrated and more accurate than any single one | +0.2 over E07 | +0.2 held-out | 4 h more per teacher |
| E09 | Final model on all 50k (`--val 0`) with the adopted recipe, 2 to 3 seeds, choose by the seed-0 held-out run | 10% more data, and the held-out run of the same recipe stands in for its score | +0.1 to +0.2 public | no held-out regression | 1x per seed |
| E10 | Architecture refinements: PyramidNet-style gradual widening, ShakeDrop or stochastic depth, SE blocks | PyramidNet with ShakeDrop is among the best CIFAR families per parameter | +0.2 to +0.5 | +0.3 held-out | 1x per variant; **dropped 2026-11-04**: the student is not the bottleneck (83 of E07d's 110 errors are teacher errors), and each variant needs a 3 h distillation run |
| E11 | Two models of about 2.4M each, averaged, against one 4.8M model | Ensembling small models sometimes beats one model of the same total size | unknown | beats the single model on held-out | 1x; **dropped 2026-11-04**: a smaller student copies the teachers less well, and there is no time left to test it |
| E12 | More TTA (flips plus small shifts) | Cheap averaging at inference time | +0.1 | +0.1 held-out | minutes |

## Ruled out

| Idea | Reason |
|------|--------|
| Test-time BN adaptation, pseudo-labelling or any training on the test images | The rules forbid using evaluation images for training, fine-tuning or model selection |
| CIFAR-10 test set, CIFAR-10.1/10.2, CIFAR-100 or pretrained weights | External data and weights are prohibited, and looking up test labels counts as cheating |
| Ensembles whose summed parameters exceed 5M | The limit applies to the whole final model |
| Tuning thresholds or choosing between close models on the public board | 1,000 images give a noise of about 0.009, so such choices overfit the public half |
