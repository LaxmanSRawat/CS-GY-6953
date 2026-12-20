# Strategies

Every experiment, with its expectation and bar set **before** it ran, and its results afterwards. The proposal (`proposal.md`) has the reasoning.

**How to read the scores.** Unless noted, numbers are the median over 16 test problems of the relative gradient norm after that many iterations (lower is better), then the median over 3 training seeds. "Energy gap" is the median of (final energy - L-BFGS energy at 500) / L-BFGS energy; negative means a lower minimum than L-BFGS found. Setting "main" is a 32x32 grid, stiffness 30, order strength 1, nematic energy, inside the training range. Base model: Muon, lr 1e-3, 8,000 steps, batch 8, training solves of 10 to 60 iterations, 1-step history, global step size.

**Reference rows (main setting):**

| Solver | @30 | @60 | @150 | @300 | @500 | Energy gap |
|---|---|---|---|---|---|---|
| L-BFGS | 3.5e-2 | 1.1e-2 | 3.0e-3 | 1.9e-5 | 2.2e-9 | 0 |
| Tuned gradient descent | 2.8e-2 | 1.2e-2 | 2.4e-3 | 9.5e-5 | 1.5e-5 | +32% |
| Learned, base | 2.5e-2 | 4.6e-3 | 4.0e-4 | 1.4e-5 | 4.1e-7 | -0.8% |

## Tried

| ID | Change | Expected / bar | Result | Verdict |
|---|---|---|---|---|
| P0 | Zero-shot NeDO cloth weights on a polar (arrow) energy (session 1) | transfers at all | diverges | **rejected**; cloth weights need retraining |
| P1 | Cloth weights + 400 fine-tuning steps vs scratch, polar energy | pretraining helps | ~4x better at 60 iterations than scratch at 400 steps; scratch at 10,000 steps ~17x better than classical at 30 but blew up after ~150 | superseded by training from scratch on the nematic energy |
| P2 | Pilot, nematic, AdamW 4k / Muon 4k / Muon 12k, 1 seed (`runs/pilot`) | Muon ≥ AdamW | Muon 4k: 6.7e-3 @60, 3.8e-4 @150, gap +0.3%; AdamW 4k loses to GD; 12k no better than 4k | **adopted**: Muon, 8,000 steps |
| MAIN | Base model, 3 seeds | H1: wins early, L-BFGS wins late | 2.5x better @60, 6x @150, tie @300, loses @500; little gain @30 (2.5e-2 vs 2.8e-2); 0 failures | **H1 supported from 60 iterations on** |
| A-h30 | Training solves up to 30 | H2: less stable late, faster early | 9.6e-3 @60, 1.3e-3 @300 (100x worse than base), 4.2e-4 @500 | worse late, as expected |
| A-h120 | up to 120 | more stable, slower early | 4.8e-3 @60, 3.1e-4 @150, 3.3e-7 @500 | **ties or slightly beats base** |
| A-h240 | up to 240 | most stable, slowest early | 1.5e-2 @60 (worse than both baselines), 1.4e-6 @500 | slow early, no late gain |
| B-no_history | history 0 | H3: hurts | stalls: 3.5e-2 @60, 1.4e-2 @500, gap +21% | **H3 supported**: memory is essential |
| B-history3 | 3-step history (paper's design) | small gain | 4.4e-3 @60, 2.8e-4 @150, **1.2e-7 @500** (all 3 seeds ~3x better than base late), gap -0.2% | **best late**; also the only model that holds up in the videos |
| B-fixed_scale | constant step, no learned scale | H3: hurts | stalls near 8e-4 from 300 on | **H3 supported**: learned step size is essential |
| B-per_node | per-node step size | unclear | 6.9e-3 @60 (slightly worse), 1.2e-7 @500 (3x better) | better late, worse early |
| C-adamw_lr1e-3 | AdamW instead of Muon | Muon matters | blew up in 2 of 3 seeds (56% and 68% of problems at 500); median 1.1e2 @500 | **Muon clearly better** |
| C-adamw_lr3e-4 | AdamW, lower lr | fairer AdamW | stable, 9.0e-3 @60, 2.0e-3 @150 (5x worse than base), gap +1.2% | Muon still better |
| D-cap | cap global step at 0.3 | fixes blow-ups | base: slightly worse (7.4e-7 @500); AdamW 1e-3: 1.1e2 → 1.9e-3 | helps unstable models only |
| D-safeguard | revert + GD step if energy rises | fixes blow-ups | base: never triggers (identical); AdamW 1e-3: 1.1e2 → 2.5e-4; h30: 4.2e-4 → 5.3e-5 | **rescues unstable models at no cost** |
| D-hybrid | learned 30 iterations then L-BFGS | H4: best for accuracy | base 1.5e-10 @500 (best of all) but worse @60-150 (switches at 30); rescues AdamW (5.0e-10) and no_history (6.5e-10) | **H4 supported** for high accuracy |
| E-soft | stiffness 3 | wins | 2.2e-6 @150 vs 4.4e-5 L-BFGS (20x) | strong win |
| E-stiff_x10 | stiffness 300 | weaker | 1.5e-3 @150 vs GD 1.3e-3 | advantage gone |
| E-order_x10 | order strength 10 | weaker | 3.6e-3 @150 vs GD 5.6e-3, but 9.3e-4 @300 vs GD 8.1e-5; 1 of 16 failed in one seed | behind GD late |
| E-grid64/128 | larger grids | unclear | still ahead @60 (7.9e-3 / 6.3e-3 vs ~1.2e-2), behind from 150 on | generalises only early |
| CTRL-polar | arrow energy | easier | 7.9e-4 @60 vs GD 2.1e-3, then stalls, loses by 150 | fast early, plateaus |
| V60 | Simulation video, 96x96, stiffness 10, 120 steps, 60 iterations per step (seed-0 models) | learned keeps up | median share of each step undone: L-BFGS 0.00%, 3-step memory 0.00%, GD 2%, AdamW 4%, base 46%, no memory 100%, cloth model blows up | **qualifies H1**: base struggles on smooth starts |
| V20 | same, 20 iterations per step | — | L-BFGS 0.01%; AdamW 60%, 3-step 90%, base 94%, no memory 100%, GD 105%, cloth 117% | only L-BFGS copes |
| VST | same, 60 iterations, stiffness 300 | — | L-BFGS 0%; 3-step 51%, AdamW 71%, GD 85%, base 95%, no memory 100%, cloth diverges | only L-BFGS copes |

## Where things stand (2026-12-20)

- **Benchmark (random starts):** the recipe carries over. With Muon, the learned solver is 2.5x (60 iterations) to 6x (150) ahead of the best classical solver; learned-then-L-BFGS is the most accurate overall. Memory and the learned step size are essential; Muon is essential; 3-step memory is ~3x better late.
- **Simulation (smooth starts):** L-BFGS wins. The likely cause is training only on random starts (distribution shift). 3-step memory is the exception at 60 iterations per step.
- **Cost:** on CPU, 15 ms per learned iteration against 1.2 (GD) and 4 (L-BFGS); no GPU timing yet.
- **Why the simulation gap (checked in NeDO's code):** NeDO trains on episodes of 1 to 128 time steps with 10, 20 or 30 iterations each, starts each time step from its own previous result, and keeps the network's memory (including the learned step size) across time steps. We trained on single solves from random noise and reset the memory every time step, in training and in the videos. So we have not yet reproduced NeDO's training recipe.
- **Hypotheses:** H1 supported from 60 iterations, qualified by the videos; H2 partly (short horizons hurt late, very long hurt early, no stability gain because base was stable); H3 supported; H4 supported.

## Planned

| ID | Idea | Expected | Bar (set before running) | Priority |
|---|---|---|---|---|
| M01 | Carry the network's memory across time steps in the video simulations (existing models, no retraining), as NeDO does | base improves a lot at 20 iterations per step, where resetting the step size to 1e-4 wastes most of the budget | informative either way: report the change in median undone for V60 and V20 (base now 46% and 94%). A drop below 10% in V60 means the memory reset explains most of the gap | **first**, about 20 min per video |
| G01 | Run training and videos on Colab Pro (GPU) | faster runs | an 8,000-step base run takes under 10 minutes; if not, raise batch size (and retrain base at that batch for fair comparison) | before S01 |
| S01 | NeDO-style training across time steps: episodes of 1 to 32 time steps (unlocked gradually), 10/20/30 iterations per step, memory carried, next step from own result | fixes the simulation failure | V60 with memory carried: median undone ≤ 5%, **and** V20 better than the current best learned (AdamW 60%), **and** main benchmark @150 ≤ 6e-4 (at most 1.5x worse than base) | after M01 and G01, 3 seeds, if time allows before Dec 22 |
| T01 | Time the learned solver and L-BFGS on a GPU (Colab T4 or HPC A100) at 32, 64, 128 grids | learned closer to classical in seconds | report whatever it shows | before the report if possible |
| R01 | Report figures: convergence (main, ablation, horizon), training curves, limits table, video stills | — | — | **required** |
