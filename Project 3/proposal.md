# Learning to Solve Liquid Crystals: What Makes a Learned Optimizer Fast and Stable?

CS-GY 6953 Deep Learning, Project 3. Report due December 22, 2026.
Team: Laxman Singh Rawat, Yathin Reddy Duvuru, Roshi Bhati

## 1. Problem statement

Many physics simulations come down to one repeated task: find the state with the lowest energy. Classical solvers do this with many small steps, and each step gets less effective as the system gets stiffer.

NeDO (Zhou et al., 2026) replaces the hand-designed step with a tiny neural network (113,574 parameters). At each iteration the network reads the current energy gradient and its own recent history, then proposes the next update. It trains without solved examples, because the energy itself is the loss. The paper shows this working for cloth and soft bodies.

We apply the same recipe to a different system, **nematic liquid crystals**, the material in LCD screens. The unknown is a field of molecule orientations instead of the positions of a mesh.

**Research question.** Does NeDO's training recipe carry over to liquid crystals, and which parts of it make the learned solver fast in the first iterations and stable over long solves?

**Why it is worth asking**

- Stability over long solves is a known weak point of learned optimizers. They train on short runs and then have to keep working far beyond them.
- NeDO's ablations were done on cloth. We test whether its design choices still matter on different physics.
- Liquid crystals bring their own difficulty: defects, where the orientation is undefined and the energy landscape has many local minima.

## 2. The physics

Each node of an N x N grid holds a 3D orientation vector n. One implicit time step from the previous state n0 minimises

    G(n) = 1/2 * sum |n - n0|^2  +  kappa * [ E_elastic(n) + beta/4 * sum (|n|^2 - 1)^2 ]

| Term | Meaning |
|---|---|
| First term | Stay close to the previous time step |
| E_elastic | Neighbouring molecules want to align |
| beta term | Keep each vector close to unit length |
| kappa | Stiffness. Larger values are harder to solve |

Nematic molecules have no head or tail, so n and -n must be the same state. Our elastic energy respects this: for each neighbouring pair it is `(|a|^4 + |b|^4 - 2(a.b)^2) / 4`. A simpler "arrow" energy, `|a - b|^2 / 2`, serves as a control.

Each problem starts from random orientations, like a liquid crystal cooled suddenly.

**Simplifications.** The model is 2D, uses one elastic constant, and has no fluid flow, electric field or wall anchoring. It is a test problem for solvers and does not predict a specific material.

## 3. Approaches

### Baselines
1. **Gradient descent with momentum**, tuned on validation problems separately for every setting and iteration budget.
2. **L-BFGS**, a strong general-purpose classical optimizer.
3. **NeDO's recipe on our energy**: same network, self-supervised loss, gradients through one update at a time, and the Muon optimizer. This is our reproduction at small scale.

### Extensions
1. **Longer training solves.** Train on solves of up to 30, 60, 120 or 240 iterations, then test every model to 500.
2. **Step cap.** Limit how large the network can make its global step size.
3. **Safeguard.** If the energy rises above its recent maximum, go back, take one plain gradient step and clear the network's memory.
4. **Hybrid.** Use the network for the first 30 iterations, then hand over to L-BFGS.

Extension 1 changes training. Extensions 2 to 4 change only how a trained model is used, so they need no extra training.

## 4. Experiments

| | Question | Compared variants |
|---|---|---|
| **A. Horizon** | Does training on longer solves improve stability, and does it cost early speed? | Max training length 30, 60, 120, 240 |
| **B. Ablation** | Which of NeDO's ingredients matter here? | No history, 3-step history, fixed step size, per-node step size |
| **C. Optimizer** | How much of the result comes from Muon? | Muon, and AdamW at two learning rates |
| **D. Fixes** | Which fix helps most per iteration? | Plain, cap, safeguard, hybrid |
| **E. Limits** | Where does it fail? | 10x stiffness, 10x order strength, grids of 64 and 128 |

Experiments A to C use 3 random seeds each. All variants get the same number of training steps and the same batch size. Longer horizons mean fewer distinct problems for the same number of steps, which we will mention when interpreting A.

**Optional transfer test:** start from NeDO's released cloth weights instead of random ones.

### How we measure
- **Main metric:** gradient size relative to the start, at 30, 60, 150, 300 and 500 iterations. One iteration is one gradient evaluation for every solver.
- **Solution quality:** final energy compared with L-BFGS. The landscape has many minima, so a small gradient alone does not mean a good solution.
- **Reliability:** worst case and share of failed solves, as well as the median.
- **Cost:** time per iteration.
- **Data split:** problems are generated with separate random seeds for training, validation and test. Test problems are used only for final numbers.

### Hypotheses
- H1. The learned solver beats both baselines in the first 150 iterations, and L-BFGS wins eventually.
- H2. Longer training solves improve accuracy and stability late in the solve, but slow early progress. The effect is larger for less stable models.
- H3. Removing the history or the learned step size hurts, as it did for cloth.
- H4. The hybrid is the best overall choice when high accuracy is needed.

## 5. Pilot results

One training seed per row, 16 test problems. The middle columns are the median relative gradient after that many iterations (lower is better). Energy gap compares the final energy with L-BFGS at 500 iterations.

| Solver | 30 | 60 | 150 | 300 | 500 | Energy gap |
|---|---|---|---|---|---|---|
| Tuned gradient descent | 2.8e-2 | 1.2e-2 | 2.4e-3 | 9.5e-5 | 1.5e-5 | +32% |
| L-BFGS | 3.5e-2 | 1.1e-2 | 3.0e-3 | 2.4e-5 | 1.8e-9 | 0 |
| Learned, AdamW, 4,000 steps | 7.9e-2 | 1.6e-2 | 6.3e-3 | 3.8e-3 | 2.1e-3 | +3.9% |
| Learned, Muon, 4,000 steps | 2.7e-2 | 6.7e-3 | 3.8e-4 | 1.3e-5 | 3.9e-7 | +0.3% |
| Learned, Muon, 12,000 steps | 2.1e-2 | 4.6e-3 | 1.0e-3 | 3.5e-5 | 5.2e-7 | +1.3% |
| Learned (Muon, 4,000) then L-BFGS | 2.7e-2 | 8.9e-3 | 6.2e-4 | 7.2e-7 | 4.9e-11 | -0.2% |

What this suggests, pending more seeds:

- **The recipe carries over.** With Muon, the network is about 2 to 6 times better than the best classical solver at 60 to 150 iterations. At 30 iterations the gain is small.
- **Muon matters a great deal.** With AdamW at this learning rate, the network loses to gradient descent.
- **More training did not clearly help.** Results levelled off after about 4,000 steps, so we use 8,000.
- **Stability is less of a problem with Muon than we expected.** No final Muon model failed on the test problems. In one run, 25% of validation solves failed at 300 iterations partway through training, then recovered. In an earlier test on the arrow energy, a network trained with AdamW blew up after about 150 iterations, and the safeguard fixed it.
- **Solvers find different minima.** From the same start, the learned solver and L-BFGS settle into different defect patterns with similar energy.

## 6. Main risk: time per iteration

On a CPU, one iteration of the learned solver took about 40 ms, against 2 ms for gradient descent and 5 ms for L-BFGS. **Measured in seconds, the learned solver currently loses.** Our energy is cheap to evaluate, so the network dominates the cost. NeDO's advantage comes on GPUs, with contact and other expensive terms.

We will report time as well as iterations, and repeat the timing on a GPU. Claims will be about iteration efficiency unless the GPU timings support more.

## 7. Schedule

| Date | Goal |
|---|---|
| Dec 16 | Code running on Colab and NYU HPC, GPU speed measured |
| Dec 17 | Main runs and Experiment A |
| Dec 18 | Experiments B and C |
| Dec 19 | Experiments D and E, timing, spare time for reruns |
| Dec 20 | Figures finished, full report draft |
| Dec 21 | Revise report, clean repository, test the README from scratch |
| Dec 22 | Submit before 11:59 pm |

If time runs short, we drop the 3-step history variant first, then the second AdamW learning rate. If everything finishes by December 18, we may add magnetic materials, which use the arrow energy plus one twisting term.

## 8. Prior work

- **NeDO**: Zhou et al., *Neural Deformable Optimizer*, 2026. [Paper](https://zhoujingyu.com/nedo.pdf), [code](https://github.com/zhojyu/nedo). Our starting point.
- **Metamizer**: Wandel et al., ICLR 2025. [arXiv:2410.19746](https://arxiv.org/abs/2410.19746). One learned optimizer for several equations, including some not seen in training. The closest earlier work.
- **Learning to learn by gradient descent by gradient descent**: Andrychowicz et al., NeurIPS 2016. [arXiv:1606.04474](https://arxiv.org/abs/1606.04474). The origin of learned update rules.
- **Lebwohl and Lasher**, *Nematic-Liquid-Crystal Order: A Monte Carlo Calculation*, Physical Review A, 1972. [doi:10.1103/PhysRevA.6.426](https://doi.org/10.1103/PhysRevA.6.426). The lattice model of nematics that our pair energy follows for unit vectors.

**Paper and code differ:** NeDO's paper describes 3 past gradients and updates as input, while the released code uses 1. Our default follows the code, and Experiment B tests 3.

## 9. Acknowledgments

The network design is adapted from NeDO (Apache-2.0). An AI assistant (Claude) helped draft this proposal and the initial code. The team is responsible for understanding and verifying both.
