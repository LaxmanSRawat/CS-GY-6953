"""Iterative solvers with one shared cost model: one iteration = one energy+gradient evaluation.

Every solver returns a Trace whose entry k describes the solver's current iterate after k evaluations
beyond the first. Residual = |gradient| relative to the starting gradient. Failed solves become inf.
"""
from dataclasses import dataclass

import torch


@dataclass
class Trace:
    n: torch.Tensor          # (B, N, N, 3) final iterate
    residual: torch.Tensor   # (K+1, B)
    energy: torch.Tensor     # (K+1, B)
    state: object = None     # the solver's memory at the end, to carry into the next time step


def _norm(g):
    return g.square().sum((1, 2, 3)).sqrt()


def _dot(a, b):
    return (a * b).sum((1, 2, 3))


def _v(s):
    return s[:, None, None, None]


class _Recorder:
    def __init__(self):
        self.r, self.e = [], []

    def add(self, energy, grad_norm):
        self.r.append(grad_norm)
        self.e.append(energy)

    def finish(self, n, state=None):
        r, e = torch.stack(self.r), torch.stack(self.e)
        r = r / r[0]
        return Trace(n, torch.nan_to_num(r, nan=torch.inf, posinf=torch.inf),
                     torch.nan_to_num(e, nan=torch.inf, posinf=torch.inf), state)


@torch.no_grad()
def solve_gd(problem, iterations, step=1.0, momentum=0.0, n=None, state=None):
    """Heavy-ball gradient descent; step is in units of 1 / problem.lipschitz(). Its memory is the velocity."""
    n = problem.n0.clone() if n is None else n.clone()
    v = torch.zeros_like(n) if state is None else state
    size, rec = _v(step / problem.lipschitz()), _Recorder()
    for k in range(iterations + 1):
        e, g = problem.value_and_grad(n)
        rec.add(e, _norm(g))
        if k < iterations:
            v = (_v(momentum) if torch.is_tensor(momentum) else momentum) * v - size * g
            n = n + v
    return rec.finish(n, v)


GD_STEPS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
GD_MOMENTA = (0.0, 0.5, 0.8, 0.9, 0.95)


def tune_gd(val_problem, budgets):
    """Grid-search step and momentum on VALIDATION problems. Returns the best pair for each budget."""
    best = {}
    for step in GD_STEPS:
        for momentum in GD_MOMENTA:
            medians = solve_gd(val_problem, max(budgets), step, momentum).residual.median(1).values
            for b in budgets:
                score = medians[b].item()
                if b not in best or score < best[b][0]:
                    best[b] = (score, {"step": step, "momentum": momentum})
    return {b: params for b, (_, params) in best.items()}


def _lbfgs_direction(g, pairs, gamma):
    """Two-loop recursion. Pairs with rho = 0 (rejected or bad curvature) drop out."""
    q, alphas = g.clone(), []
    for s_, y_, rho in reversed(pairs):
        a = rho * _dot(s_, q)
        q = q - _v(a) * y_
        alphas.append(a)
    for s_, y_, rho in pairs:                        # newest valid pair sets the initial scaling
        gamma = torch.where(rho > 0, 1 / (rho * _dot(y_, y_)).clamp_min(1e-300), gamma)
    q = q * _v(gamma)
    for (s_, y_, rho), a in zip(pairs, reversed(alphas)):
        q = q + s_ * _v(a - rho * _dot(y_, q))
    return -q


@torch.no_grad()
def solve_lbfgs(problem, iterations, memory=10, n=None, state=None):
    """Batched L-BFGS with Armijo backtracking. Rejected trial points cost an iteration.

    Its memory is the list of curvature pairs. Without a field only n0 changes between time steps, which
    leaves the energy's curvature function the same, so the pairs stay valid. A switching field or a moving
    head changes that function, and carried pairs are then only approximate. The simulation scores therefore
    run L-BFGS both carried and reset, and claims are made against the better of the two."""
    n = problem.n0.clone() if n is None else n.clone()
    rec = _Recorder()
    e, g = problem.value_and_grad(n)
    rec.add(e, _norm(g))
    pairs = list(state or [])
    d = -g / _v(problem.lipschitz())
    if pairs:
        warm = _lbfgs_direction(g, pairs, 1 / problem.lipschitz())
        d = torch.where(_v(_dot(warm, g) < 0), warm, d)
    t = torch.ones_like(e)
    for _ in range(iterations):
        slope = _dot(g, d)
        trial = n + _v(t) * d
        e_new, g_new = problem.value_and_grad(trial)
        slack = 1e-12 * e.abs()                      # tolerate round-off near convergence
        ok = torch.isfinite(e_new) & (e_new <= e + 1e-4 * t * slope + slack)
        s = torch.where(_v(ok), trial - n, 0.0)
        y = torch.where(_v(ok), torch.nan_to_num(g_new) - g, 0.0)
        sy = _dot(s, y)
        valid = sy > 1e-10 * _dot(y, y).clamp_min(1e-300)
        pairs.append((s, y, torch.where(valid, 1 / torch.where(valid, sy, 1.0), 0.0)))
        n, g = torch.where(_v(ok), trial, n), torch.where(_v(ok), g_new, g)
        e = torch.where(ok, e_new, e)
        rec.add(e, _norm(g))
        pairs = pairs[-memory:]
        fresh = _lbfgs_direction(g, pairs, 1 / problem.lipschitz())
        descent = _dot(fresh, g) < 0
        fresh = torch.where(_v(descent), fresh, -g / _v(problem.lipschitz()))
        d = torch.where(_v(ok), fresh, d)            # after a rejection: same direction, shorter step
        t = torch.where(ok, 1.0, t * 0.5)
    return rec.finish(n, pairs)


@torch.no_grad()
def solve_learned(problem, model, iterations, max_step=None, safeguard=False, window=5, n=None, state=None):
    """Run the learned optimizer.

    state:     memory to start from (a previous Trace.state), as NeDO keeps it across time steps; None
               starts fresh, with the initial step size. The final memory is returned as Trace.state.
    max_step:  cap on the global step scale (stability fix 1).
    safeguard: if the energy exceeds the maximum of the last `window` accepted energies, return to the
               last accepted iterate, take one plain gradient step, and reset the memory (fix 2).
    """
    n = problem.n0.clone() if n is None else n.clone()
    state, rec = (model.initial_state(n) if state is None else state), _Recorder()
    cap = None if max_step is None else float(torch.log(torch.tensor(max_step)))
    good_n = good_g = None
    recent = []
    for k in range(iterations + 1):
        e, g = problem.value_and_grad(n)
        rejected = None
        if safeguard:
            if k == 0:
                good_n, good_g, good_e = n, g, e
            else:
                ceiling = torch.stack(recent).amax(0)
                rejected = ~(torch.isfinite(e) & (e <= ceiling + 1e-12 * ceiling.abs()))
                m = _v(rejected)
                n, g, e = torch.where(m, good_n, n), torch.where(m, good_g, g), torch.where(rejected, good_e, e)
                good_n, good_g, good_e = n, g, e
            recent = (recent + [e])[-window:]
        rec.add(e, _norm(g))
        if k == iterations:
            break
        if rejected is not None:
            state = state.where(rejected, model.initial_state(n))
        update, state = model(g, state)
        if cap is not None and bool((state.log_scale > cap).any()):
            clipped = state.log_scale.clamp_max(cap)
            update = update * (clipped - state.log_scale).exp()
            state.log_scale = clipped
        step = update.to(n.dtype)
        if rejected is not None:
            step = torch.where(_v(rejected), -g / _v(problem.lipschitz()), step)
        n = n + step
    return rec.finish(n, state)


def solve_hybrid(problem, model, iterations, switch=30, **kwargs):
    """Learned optimizer for `switch` iterations, then L-BFGS from there (stability fix 3).

    The evaluation at the hand-off point is counted once, because L-BFGS can reuse it."""
    if iterations <= switch:
        return solve_learned(problem, model, iterations, **kwargs)
    first = solve_learned(problem, model, switch, **kwargs)
    bad = ~torch.isfinite(first.residual[-1])
    start = torch.where(_v(bad), problem.n0, first.n)
    second = solve_lbfgs(problem, iterations - switch, n=start)
    _, g0 = problem.value_and_grad(problem.n0)
    _, gs = problem.value_and_grad(start)
    ratio = _norm(gs) / _norm(g0)
    return Trace(second.n, torch.cat((first.residual, second.residual[1:] * ratio)),
                 torch.cat((first.energy, second.energy[1:])))
