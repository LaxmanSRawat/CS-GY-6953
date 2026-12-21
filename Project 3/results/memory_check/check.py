"""Memory reset or carried across time steps: 3 training seeds, 4 test starts, 32x32 grid, 60 time steps.

Runs one solver; from Project 3: python results/memory_check/check.py KAPPA BUDGET lbfgs|main/base_s0 CARRY(0|1)
Prints, per start, the median share of a step left undone (percent), scored on every 4th step."""
import json, sys, time
import torch
sys.path.insert(0, ".")
from nedo_lc.model import load_model
from nedo_lc.problem import Problem, fixed_problem
from nedo_lc.solvers import solve_lbfgs, solve_learned
torch.set_num_threads(1)
kappa, budget, name, carry = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4] == "1"
start = fixed_problem("test", 4, 32, kappa, 1.0)
model = None if name == "lbfgs" else load_model(f"runs/{name}/model.pt")[0]
t0, n, state, und = time.time(), start.n0, None, []
for s in range(1, 61):
    p = Problem(n, start.kappa, start.beta)
    tr = solve_lbfgs(p, budget) if model is None else solve_learned(p, model, budget, state=state if carry else None)
    n, state = tr.n, tr.state
    if not torch.isfinite(n).all():
        und.append(torch.full((4,), torch.inf, dtype=torch.float64)); break
    if s % 4 == 0:
        g_in, g_out = p.energy(p.n0), p.energy(n)
        g_star = torch.minimum(p.energy(solve_lbfgs(p, 150, n=n).n), g_out)
        und.append((g_out - g_star) / (g_in - g_star).clamp_min(1e-300))
u = torch.stack(und)
ok = bool(torch.isfinite(u).all())
print(json.dumps(dict(kappa=kappa, budget=budget, solver=name, carry=carry, finite=ok,
      median_pct=[round(100 * x, 3) for x in u.quantile(0.5, 0).tolist()] if ok else "diverged",
      sec=round(time.time() - t0))), flush=True)
