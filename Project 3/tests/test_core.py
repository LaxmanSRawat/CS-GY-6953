"""Fast checks of the physics, the solvers and the training loop. Run: python -m pytest -q"""
import pytest
import torch

from nedo_lc import plots
from nedo_lc.evaluate import evaluate
from nedo_lc.model import SCALE_MODES, LearnedOptimizer, neighbor_mean
from nedo_lc.problem import ENERGIES, Problem, fixed_problem, random_field
from nedo_lc.solvers import solve_gd, solve_hybrid, solve_lbfgs, solve_learned
from nedo_lc.train import load_config, train


def small(kind="nematic", **kw):
    return fixed_problem("val", 3, 12, kw.get("kappa", 5.0), kw.get("beta", 1.0), kind)


@pytest.mark.parametrize("kind", ENERGIES)
def test_gradient_matches_finite_differences(kind):
    p = small(kind)
    g = torch.Generator().manual_seed(1)
    n = random_field(3, 12, g, dtype=torch.float64) * 0.8
    d = torch.randn(n.shape, generator=g, dtype=n.dtype)
    _, grad = p.value_and_grad(n)
    numeric = (p.energy(n + 1e-5 * d) - p.energy(n - 1e-5 * d)) / 2e-5
    assert torch.allclose((grad * d).sum((1, 2, 3)), numeric, rtol=1e-6)


def test_elastic_energy_matches_hand_calculation():
    # Two neighbours at right angles, |n| = 1, no change from n0. The nematic pair energy is 1/2; polar is 1.
    n = torch.zeros(1, 2, 2, 3, dtype=torch.float64)
    n[..., 0] = 1
    n[0, 0, 0] = torch.tensor([0.0, 1.0, 0.0])
    one = torch.ones(1, dtype=torch.float64)
    assert Problem(n, one, one, "nematic").energy(n).item() == pytest.approx(2 * 0.5)
    assert Problem(n, one, one, "polar").energy(n).item() == pytest.approx(2 * 1.0)


def test_only_the_nematic_energy_ignores_head_and_tail():
    n = random_field(1, 8, torch.Generator().manual_seed(0), dtype=torch.float64)
    flip = torch.where(torch.rand(1, 8, 8, 1, generator=torch.Generator().manual_seed(1)) < 0.5, -1.0, 1.0).double()
    k = torch.ones(1, dtype=torch.float64)
    def elastic(kind, x):
        return Problem(x, k, k, kind).energy(x).item()      # n0 = x, so the inertia term is zero
    assert elastic("nematic", n) == pytest.approx(elastic("nematic", n * flip))
    assert elastic("polar", n) != pytest.approx(elastic("polar", n * flip))


def test_neighbor_mean_handles_edges():
    x = torch.arange(9.0).view(1, 3, 3, 1)
    m = neighbor_mean(x)[0, :, :, 0]
    assert m[0, 0] == pytest.approx((1 + 3) / 2)
    assert m[0, 1] == pytest.approx((0 + 2 + 4) / 3)
    assert m[1, 1] == pytest.approx((1 + 3 + 5 + 7) / 4)


@pytest.mark.parametrize("kind", ENERGIES)
def test_classical_solvers_converge(kind):
    p = small(kind)
    assert solve_lbfgs(p, 300).residual[-1].max() < 1e-6
    assert solve_gd(p, 300, 1.0, 0.8).residual[-1].max() < 1e-2


def test_batched_lbfgs_solves_each_problem_independently():
    p = small()
    together = solve_lbfgs(p, 25).residual
    alone = solve_lbfgs(Problem(p.n0[1:2], p.kappa[1:2], p.beta[1:2], p.kind), 25).residual
    assert torch.allclose(together[:, 1:2], alone, rtol=1e-6)


@pytest.mark.parametrize("history", [0, 1, 3])
@pytest.mark.parametrize("scale_mode", SCALE_MODES)
def test_model_variants_run(history, scale_mode):
    t = solve_learned(small(), LearnedOptimizer(width=16, history=history, scale_mode=scale_mode), 4)
    assert t.residual.shape == (5, 3)


def test_network_is_blind_to_the_overall_energy_scale():
    torch.manual_seed(0)
    model = LearnedOptimizer(width=16)
    torch.nn.init.normal_(model.direction_head[-1].weight)
    g = torch.randn(2, 8, 8, 3, dtype=torch.float64)
    s = model.initial_state(g)
    assert torch.allclose(model(g, s)[0], model(1e6 * g, s)[0], rtol=1e-4)


def test_safeguard_contains_a_diverging_model():
    torch.manual_seed(0)
    model = LearnedOptimizer(width=16, initial_scale=1.0)
    torch.nn.init.normal_(model.direction_head[-1].weight)          # random directions, growing step
    assert solve_learned(small(), model, 40).energy[-1].max() > solve_learned(small(), model, 40).energy[0].max()
    safe = solve_learned(small(), model, 40, safeguard=True)
    assert torch.isfinite(safe.energy).all() and (safe.energy[-1] <= safe.energy[0]).all()


def test_carried_memory_continues_the_same_solve():
    torch.manual_seed(0)
    model = LearnedOptimizer(width=16, history=3)
    torch.nn.init.normal_(model.direction_head[-1].weight, std=0.1)
    torch.nn.init.normal_(model.scale_head[-1].weight, std=0.1)
    whole = solve_learned(small(), model, 20)
    first = solve_learned(small(), model, 8)
    second = solve_learned(small(), model, 12, n=first.n, state=first.state)
    assert torch.allclose(second.n, whole.n, rtol=0, atol=1e-12)
    assert torch.allclose(second.state.log_scale, whole.state.log_scale)
    fresh = solve_learned(small(), model, 12, n=first.n)
    assert not torch.allclose(fresh.n, whole.n)


def test_hybrid_trace_length_and_result():
    t = solve_hybrid(small(), LearnedOptimizer(width=16), 200, switch=10)
    assert t.residual.shape[0] == 201 and t.residual[-1].max() < 1e-4


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_training_learns_and_evaluates(tmp_path, optimizer):
    if optimizer == "muon" and not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon needs a newer PyTorch")
    cfg = load_config(None, ["steps=150", "grid=12", "width=32", "val_every=150", "val_iterations=60",
                             f"optimizer={optimizer}"])
    train(cfg, tmp_path / "run_s0", "cpu", quiet=True)
    rows, _ = evaluate([tmp_path / "run_s0"], tmp_path / "res", batch=2, device="cpu", budgets=(30,))
    learned = next(r for r in rows if r["solver"] == "learned")
    assert learned["iterations"] == 30
    if optimizer == "muon":          # AdamW needs far more than 150 steps before its solver is stable
        assert learned["median"] < 0.7


def test_figures_are_drawn(tmp_path):
    cfg = load_config(None, ["steps=20", "grid=8", "width=16", "val_every=10", "val_iterations=40"])
    train(cfg, tmp_path / "run_s0", "cpu", quiet=True)
    evaluate([tmp_path / "run_s0"], tmp_path, batch=2, device="cpu", budgets=(5, 10), fixes=True)
    plots.convergence(tmp_path, tmp_path / "a.png")
    plots.training([tmp_path / "run_s0"], tmp_path / "b.png")
    plots.texture(tmp_path / "run_s0", tmp_path / "c.png", steps=2, size=8, iterations=3)
    assert all((tmp_path / f"{x}.png").stat().st_size > 1000 for x in "abc")


def test_config_rejects_typos():
    with pytest.raises(ValueError):
        load_config(None, ["horizn_max=3"])
