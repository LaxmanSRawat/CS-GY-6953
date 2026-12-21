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
| B-history3 | 3-step history (paper's design) | small gain | 4.4e-3 @60, 2.8e-4 @150, **1.2e-7 @500** (all 3 seeds ~3x better than base late), gap -0.2% | best late on CPU, but only 1.3x on the GPU rerun; the only model that held up in the videos with memory reset |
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
| E-grid64/128 | larger grids | unclear | ahead @60 (7.9e-3 / 6.3e-3 vs ~1.2e-2) and @150 (1.2e-3 / 1.8e-3 vs 3.5e-3 / 3.6e-3), level @300, behind @500 (corrected 2026-12-20: this row used to say behind from 150) | generalises up to about 300 iterations |
| CTRL-polar | arrow energy | easier | 7.9e-4 @60 vs GD 2.1e-3, then stalls, loses by 150 | fast early, plateaus |
| V60 | Simulation video, 96x96, stiffness 10, 120 steps, 60 iterations per step (seed-0 models) | learned keeps up | median share of each step undone: L-BFGS 0.00%, 3-step memory 0.00%, GD 2%, AdamW 4%, base 46%, no memory 100%, cloth model blows up | explained by M01: the memory reset |
| V20 | same, 20 iterations per step | — | L-BFGS 0.01%; AdamW 60%, 3-step 90%, base 94%, no memory 100%, GD 105%, cloth 117% | only L-BFGS copes when memory is reset; see M01 |
| VST | same, 60 iterations, stiffness 300 | — | L-BFGS 0%; 3-step 51%, AdamW 71%, GD 85%, base 95%, no memory 100%, cloth diverges | only L-BFGS copes when memory is reset; carried version not run yet |
| M01 | Carry the network's memory across time steps, no retraining (videos: L4, one start, seed-0 models; check: `results/memory_check/`, 3 seeds x 4 starts, 32x32 grid, same machine) | base improves a lot; below 10% in V60 means the reset explains most of the gap | V60: base **46% → 0.01%**, 3-step 0.00%, L-BFGS 0.00%, GD 2.4%, AdamW diverges (was 4%). V20: base **94% → 3.0%**, 3-step 90% → 1.8%, L-BFGS 0.19%, GD 104%, AdamW 99.7%. Check at 20 iterations: reset 66-97%, carried 0.2-0.5%, L-BFGS 0.0-0.4%; at 60 nearly all solves converge either way | **bar met: the memory reset explains most of the gap** |
| G01 | Training on a Colab L4 | 8,000 steps under 10 min | 2.0 min at batch 8 (15 ms per step); same time per step up to batch 32, 22.5 ms at 64 | **bar met**; batch stays 8 so runs stay comparable |
| T01 | Time the solvers on the L4 | report what it shows | ms per iteration, learned / L-BFGS / GD: 3.6 / 5.5 / 2.1 (32), 6.6 / 5.3 / 2.1 (64), 6.7 / 5.4 / 2.2 (128); on CPU 15.2 / 4.0 / 1.2 (32) | the GPU removes most of the learned solver's cost penalty |

| S01a pilot | `episodes/timestep` on Laxman's Mac, 3 seeds, before NeDO's two safety checks were copied; scored on 2 **validation** simulations (64x64, 36 steps, 20 iterations) | find problems before using the GPU | seed 1 ended with every weight NaN; seed 2 blew up in 1 of 2 simulations at stiffness 10. At stiffness 30 seeds 0 and 2 leave 8.2% and 6.0% undone against 35-76% for base (L-BFGS 3.0% carried, 5.3% reset). At stiffness 10: seed 0 4.0%, base 0.7-16%, L-BFGS 4.0% / 1.5% | promising, **not a result**. Fixed: episodes whose state is out of shape are thrown away when a time step ends, and updates with non-finite gradients are skipped, both as in NeDO. Gradient descent is now tuned on whole validation simulations, because the old tuning blew up at stiffness 30 |
| S01a pilot 2 | same, with NeDO's two safety checks; same validation simulations | all seeds survive | no seed destroys itself. Undone at stiffness 30: 27%, 9.4%, 6.0% (base 35%, 76%, 49%); at stiffness 10: 4.6%, 1.3%, and seed 2 blows up in 1 of 2 simulations in time step 3, when its step size runs away. With the safeguard on, seed 2 has no failure and leaves 2.8%; at stiffness 30 it leaves seed 2 unchanged and seed 0 worse (27% to 38%) | training is fixed. S01a's "no failed simulation" bar is at risk from seed 2; the bar stays, and the safeguard is reported as a separate row (`rollout.py --safeguard`) |
| S01 training (Colab L4, 2026-12-21) | S01a (3 runs) and S01b (6 runs, side by side, about 26 ms per step) trained to the end. Numbers here are the **training check only**: 4 validation simulations, 32x32, stiffness 10, 24 steps, 20 iterations, memory carried | all runs finish without failures | no failure in any final model. Undone, seeds 0/1/2: `nedo_full` **0.015 / 0.005 / 0.004%**, `single_long` 0.20 / 0.17 / 0.16%, `timestep` (S01a) 0.08 / 0.19 / 0.04%, `main/base` (CPU models) 1.7 / 0.45 / 0.28%, L-BFGS 0.38% carried or reset. Random starts @150: `nedo_full` 1.5e-3 / 5.3e-5 / 1.6e-4, `single_long` 2.5e-4 / 2.3e-4 / 2.3e-4 | promising, **not the verdict**: the bars need the test scoring at stiffness 10 and 30 on 64x64. `nedo_full` had brief failures during training (seed 0 at step 330,000, half the simulations; seed 1 at 430,000, a quarter) that were gone at the next report |
| S01a | `episodes/timestep` scored on 8 **test** simulations (64x64, 60 steps, memory carried) and the main benchmark; tables in `results/gpu/s01_tables.txt` | bar: undone at 20 iterations below base's at stiffness 10 and 30 in all seeds, no failed simulation, main @150 ≤ 6e-4 | medians: stiffness 10 0.16% (base 0.65%), stiffness 30 8.8% (base 13%), main @150 2.7e-4. But simulations fail in at least one seed (worst seed 12% at stiffness 10, 25% at stiffness 30) | **bar missed** twice over: simulations fail in every seed, and seed 1 is worse than base at stiffness 30 (21% against 13.5%). With the safeguard (separate row): no failures, 0.27 / 0.40 / 0.21% at stiffness 10 and 9.3 / 10.0 / 7.4% at 30, all below base |
| S01b | `nedo/nedo_full` against `nedo/single_long`, same scoring | bars: lower undone in all seeds at stiffness 10 and 30; "beats L-BFGS" = lower median than its better memory choice | **20 iterations**, nedo_full / single_long / base / L-BFGS (better) / GD (better): stiffness 10 **0.012** / 0.30 / 0.65 / 0.67 / 5.0%; stiffness 30 3.4 / 69 / 13 / **2.2** / 3.2%; stiffness 300 (10x outside training) 60 / 96 / 74 / **27** / 44%. **60 iterations**: all 0.000% at 10; at 30 0.003 / 0.14 / 0.27 / **0.000** / 0.24%; at 300 22 / 97 / 38 / **0.012** / 8.5%. nedo_full never fails; single_long's worst seed fails 25-62% everywhere except stiffness 10 at 20 iterations. **Random starts**, nedo_full against the best classical: 3.9e-3 / 1.1e-2 @60, **1.1e-4 / 2.4e-3 @150**, **8.5e-7 / 2.5e-5 @300**, 4.6e-9 / 2.5e-9 @500 (base 3.3e-7) | **Problems: bar met**, all three seeds at both stiffnesses (stiffness 10: 0.012 / 0.008 / 0.013% against 0.40 / 0.28 / 0.30%; stiffness 30: 2.8 / 3.4 / 5.1% against 99 / 15 / 69%), and the worst nedo_full seed beats the best seed of every other learned model. **Length alone: bar missed** (single_long is worse than base at stiffness 30). **Beats L-BFGS in simulations: only at stiffness 10 with 20 iterations** (56x less undone). Our guess that single solves would win from random starts was wrong from 60 iterations on at 32x32 |
| S01-safe | The safeguard on `timestep` and `single_long`, stiffness 10 and 30 | removes the failures | no failures left in either. `timestep` keeps its accuracy or improves; `single_long` gets much worse at stiffness 10 with 20 iterations (0.3% to 31-91%) and at 30 with 60 (0.14% to 61-80% in seeds 1 and 2) | the safeguard makes S01a usable but does not rescue single-solve training |
| S02a | **Display with switching pixels** (`rollout.py --settings f10 f30`): the S01 simulations plus an electric field of 16-node pixels that each turn by 60 degrees every 5 time steps, so the crystal never settles. It is our counterpart to the moving body in NeDO's cloth. Models as trained in S01, **no retraining**; none has ever seen a field. Field strength 0.05 was chosen from near-exact solves only (at 0.1 the reference solve does not always converge). One look at 2 validation simulations (seed 0, stiffness 30, 3 scored steps) was taken while checking the scoring | (1) *survives*: no failed simulation for nedo_full in any seed. (2) *beats L-BFGS*: median undone at 20 iterations below the better of L-BFGS carried and reset in all 3 seeds, judged separately at stiffness 10 and 30. (3) *training problems still matter*: below single_long and base in all 3 seeds at both | Undone at 20 iterations, seeds 0/1/2. **Stiffness 10:** nedo_full **0.058 / 0.051 / 0.080%**, single_long 0.41 / 0.47 / 0.40%, base 1.0 / 0.69 / 1.1%, L-BFGS 1.65% (better choice), GD 1.8%. **Stiffness 30:** nedo_full 43 / 8.7 / 7.8%, single_long 11.4 / 12.6 / 9.2%, base 14 / 11 / 15%, L-BFGS 18.9%, GD 26%. At 60 iterations and stiffness 30: nedo_full 0.14 / 0.08 / 0.16%, L-BFGS 0.21%, GD 0.26%. nedo_full fails at stiffness 30: seed 0 in 75% of simulations at 20 iterations and 12% at 60, seed 1 in 12% at 20. Files: `results/field/` | (1) *survives*: **missed** (stiffness 30). (2) *beats L-BFGS*: **met at stiffness 10** (20x to 32x less undone), **missed at 30** because of seed 0; seeds 1 and 2 leave less than half of what L-BFGS does. (3) *training problems still matter*: met at 10, **missed at 30** because of seed 0. So S02b runs |

## GPU replication (Colab L4, 2026-12-20)

Laxman retrained 30 of the 33 runs on the GPU (all but the polar control), same configs and seed numbers. The GPU draws different training problems, so this is a second sample of each variant, though not fully independent (same initial weights). Medians over 3 seeds, main setting; the tables are in the outputs of `notebooks/colab.ipynb`.

| Variant | @60 CPU / GPU | @150 CPU / GPU | @500 CPU / GPU | Holds up? |
|---|---|---|---|---|
| base | 4.6e-3 / 6.6e-3 | 4.0e-4 / 4.5e-4 | 4.1e-7 / 3.3e-7 | yes, but the lead at 60 is 1.7x to 2.5x |
| history3 | 4.4e-3 / 4.2e-3 | 2.8e-4 / 3.3e-4 | 1.2e-7 / 2.5e-7 | **"3x better late" does not**: 1.3x on GPU |
| per_node | 6.9e-3 / 4.9e-3 | 2.9e-4 / 2.5e-4 | 1.2e-7 / 1.8e-7 | better late (3x, then 1.8x); "worse early" does not |
| fixed_scale | 9.1e-3 / 7.7e-3 | 1.2e-3 / 1.0e-3 | 8.2e-4 / 8.3e-4 | yes, stalls |
| no_history | 3.5e-2 / 3.0e-2 | 1.6e-2 / 1.6e-2 | 1.4e-2 / 7.6e-3 | yes, stalls |
| h30 | 9.6e-3 / 1.3e-2 | 5.0e-3 / 2.5e-3 | 4.2e-4 / 1.5e-4 | yes, much worse late |
| h120 | 4.8e-3 / 7.8e-3 | 3.1e-4 / 4.6e-4 | 3.3e-7 / 4.1e-7 | yes, about equal to base |
| h240 | 1.5e-2 / 1.1e-2 | 7.8e-4 / 8.4e-4 | 1.4e-6 / 1.2e-6 | yes, slow early, no late gain |
| adamw 1e-3 | 1.0e-2 / 1.0e-2 | 4.6e-3 / 2.7e-3 | 1.1e2 / 1.4e-3 | far worse than Muon both times; the blow-up depends on the seed |
| adamw 3e-4 | 9.0e-3 / 9.9e-3 | 2.0e-3 / 1.6e-3 | 2.0e-4 / 1.4e-4 | yes, about 4x to 5x worse than Muon @150 |
| base + L-BFGS | 8.7e-3 / 1.2e-2 | 9.6e-4 / 7.9e-4 | 1.5e-10 / 1.0e-10 | yes, most accurate |

## Where things stand (2026-12-21, after S01)

- **S01, NeDO's full recipe:** the strongest learned model so far, and the only S01 variant with no failed test simulation. In simulations it beats L-BFGS clearly at stiffness 10 with 20 iterations per step, is behind it at 30 (3.4% against 2.2%) and well behind at 300. From random starts it leads the classical solvers 22x at 150 iterations and 29x at 300, and nearly ties L-BFGS at 500, where base was over 100x behind. Training longer on single solves does not give this: it makes simulations worse at stiffness 30 and unstable.
- The bullets below were written before S01.
- **Benchmark (random starts):** the recipe carries over and replicates. The learned solver is 1.7x to 2.5x ahead of the best classical solver at 60 iterations and 5x to 6x at 150; learned-then-L-BFGS is the most accurate overall. Memory, the learned step size and Muon are essential. 3-step memory is at most slightly better than 1-step.
- **Simulation (smooth starts):** the earlier failure came from resetting the memory at each time step. With memory carried, as NeDO does, and **no retraining**, the base model matches L-BFGS at 60 iterations per step and leaves 3% undone at 20 (L-BFGS 0.2%). Training only on random starts was not the main problem.
- **Limits:** carrying memory does not rescue every model. The AdamW model (one unstable seed) now diverges at 60 iterations per step, and the cloth model still blows up. Stiffness 300 with memory carried has not been run.
- **Cost (L4, batch 16; 4 problems at grid 128):** per iteration the learned solver takes 3.6 ms on a 32 grid against 5.5 for L-BFGS and 2.1 for GD, and 6.6 against 5.3 and 2.1 on 64 and 128 grids. So on the small grid it beats L-BFGS in seconds too, but tuned GD remains cheapest per iteration and is competitive in seconds. One timing run each.
- **Training recipe:** before S01 every model was trained on single solves from random noise. S01 trains on NeDO's simulations of 1 to 128 time steps.
- **Hypotheses:** H1 supported from 60 iterations; H2 partly (short horizons hurt late, very long hurt early); H3 supported, and strengthened by M01 (memory matters across time steps too); H4 supported.

## Planned

| ID | Idea | Expected | Bar (set before running) | Priority |
|---|---|---|---|---|
| VST-carry | Stiffness 300 video with memory carried (notebook section 6, last cell) | base improves, maybe not to L-BFGS's level | base below 10% undone (was 95%) means memory fixes the stiff case too; otherwise stiffness is a real limit to report | low: the S01 scoring already shows base leaving 37-42% at stiffness 300 with memory carried (64x64, 60 iterations), so stiffness is a real limit |
| S02b | NeDO's recipe again (`field/nedo_field`), identical to nedo_full except that half of the training simulations have the switching field (strength 0.01 to 0.1, pixels of 6 to 16 nodes, turns of 30 to 90 degrees every 2 to 8 time steps) | no more blow-ups, and better at stiffness 30 with a field; about equal without one | median undone at 20 iterations below S02a's nedo_full in all 3 seeds at both stiffnesses, **and** no failed simulation. "Beats L-BFGS under a field" as in S02a (2). Also report the no-field settings k10 and k30: more than 2x worse than nedo_full there is a cost to state | **now**, Colab, notebook section 9 |
| R01 | Report figures: convergence (main, ablation, horizon), training curves, limits table, video stills | — | — | **required** |
