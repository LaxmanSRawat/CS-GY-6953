"""Fast checks of the physics, the solvers and the training loop. Run: python -m pytest -q"""
import pytest
import torch

from nedo_lc import plots
from nedo_lc.evaluate import evaluate
from nedo_lc.model import SCALE_MODES, LearnedOptimizer, neighbor_mean
from nedo_lc.problem import display_field, ENERGIES, Problem, fixed_problem, random_field
from nedo_lc.rollout import rollout, score, tune_gd_in_simulation
from nedo_lc.solvers import solve_gd, solve_hybrid, solve_lbfgs, solve_learned
from nedo_lc.train import EpisodePool, load_config, train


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


EPISODES = ["grid=8", "width=16", "horizons=[1, 2, 4]", "iteration_budgets=[2, 3]", "pool_size=5",
            "batch_size=3", "horizon_unlock_steps=10", "dtype=float64", "val_iterations=60", "val_batch=2"]


def test_gd_memory_continues_the_same_solve():
    whole = solve_gd(small(), 20, 1.5, 0.8)
    first = solve_gd(small(), 8, 1.5, 0.8)
    assert torch.allclose(solve_gd(small(), 12, 1.5, 0.8, n=first.n, state=first.state).n, whole.n, atol=1e-12)


def test_lbfgs_with_carried_memory_still_converges():
    first = solve_lbfgs(small(), 60)
    nxt = Problem(first.n, small().kappa, small().beta)
    warm = solve_lbfgs(nxt, 100, state=first.state)
    assert warm.residual[-1].max() < 1e-6 and (warm.energy.diff(dim=0) <= 1e-9).all()


def test_episode_pool_moves_through_time_steps_and_keeps_memory():
    cfg = load_config(None, EPISODES + ["horizons=[2]", "iteration_budgets=[3]", "pool_size=2", "batch_size=2"])
    model = LearnedOptimizer(width=16)
    pool = EpisodePool(cfg, model, torch.device("cpu"), torch.float64)
    for k in range(1, 7):
        problem, n, state = pool.batch()
        assert torch.equal(problem.n0, pool.n0[pool.picked])
        start = pool.n0.clone()
        state.log_scale = state.log_scale + 1.0
        pool.advance(n + 0.01, state, torch.tensor([False, False]), k)
        if k == 3:                                   # next time step: starts from the result, memory kept
            assert torch.allclose(pool.n0, start + 0.03) and torch.equal(pool.n0, pool.n)
            assert torch.allclose(pool.state.log_scale, model.initial_state(n).log_scale + 3.0)
        elif k < 6:
            assert torch.equal(pool.n0, start)
    assert not torch.allclose(pool.n0, start)        # episode over: new start, fresh memory
    assert torch.equal(pool.state.log_scale, model.initial_state(pool.n).log_scale) and pool.resets == 4


def test_episode_lengths_unlock_slowly_and_respect_caps():
    cfg = load_config("configs/base.yaml", ["horizons=[1, 2, 4, 8, 16, 32, 64, 128]", "grid=4",
                                            "horizon_caps={32: 2, 64: 2, 128: 2}"])
    pool = EpisodePool(cfg, LearnedOptimizer(width=16), torch.device("cpu"), torch.float32)
    assert pool.available(0, 0) == [1] and pool.available(5000, 0) == [1, 2]
    assert pool.available(500000, 0) == [4, 8, 16, 32, 64, 128]          # NeDO keeps the newest six
    for slot, h in zip(pool.slots, [128, 128, 64, 64, 32, 32] + [4] * 6):
        slot["horizon"] = h
    assert pool.available(500000, 11) == [4, 8, 16] and pool.available(500000, 0) == [4, 8, 16, 128]


def test_failed_episode_is_replaced():
    pool = EpisodePool(load_config(None, EPISODES), LearnedOptimizer(width=16), torch.device("cpu"), torch.float64)
    _, n, state = pool.batch()
    pool.advance(n * torch.nan, state, torch.tensor([True, True, True]), 1)
    assert torch.isfinite(pool.n).all() and pool.resets == 5 + 3


@pytest.mark.parametrize("extra", [[], ["field_share=0.7", "field_pixel=[3, 4]"]])
def test_interrupted_training_resumes_exactly(tmp_path, monkeypatch, extra):
    cfg = load_config(None, EPISODES + ["steps=24", "val_every=12", "ckpt_every=8"] + extra)
    whole = train(cfg, tmp_path / "whole", "cpu", quiet=True).state_dict()
    advance, calls = EpisodePool.advance, []

    def crash(self, *args):
        calls.append(1)
        if len(calls) == 20:
            raise KeyboardInterrupt
        advance(self, *args)

    monkeypatch.setattr(EpisodePool, "advance", crash)
    with pytest.raises(KeyboardInterrupt):
        train(cfg, tmp_path / "cut", "cpu", quiet=True)
    monkeypatch.setattr(EpisodePool, "advance", advance)
    resumed = train(cfg, tmp_path / "cut", "cpu", quiet=True).state_dict()
    assert all(torch.equal(whole[k], resumed[k]) for k in whole)
    assert not (tmp_path / "cut" / "checkpoint.pt").exists()


def test_rollout_marks_only_the_diverging_problem():
    def solve(p, state):
        t = solve_lbfgs(p, 40)
        t.n[1] = torch.nan
        return t
    r = rollout(small(), solve, 4, score_every=2, polish=40)
    assert r["failed"].tolist() == [False, True, False]
    assert torch.isinf(r["undone"][:, 1]).all() and (r["undone"][:, [0, 2]].nan_to_num(0) < 1e-3).all()


def test_simulation_scores_are_written(tmp_path, monkeypatch):
    monkeypatch.setitem(__import__("nedo_lc.rollout", fromlist=["x"]).SETTINGS, "k10", (12, 10.0, 1.0, 0.0))
    train(load_config(None, EPISODES + ["steps=6"]), tmp_path / "a" / "x_s0", "cpu", quiet=True)
    rows = score([tmp_path / "a" / "x_s0"], tmp_path / "sim", ["k10"], [5], "val", batch=2, steps=6, device="cpu",
                 safeguard=True)
    assert len(rows) == 6 and (tmp_path / "sim" / "sim.csv").exists()


def test_interrupted_scoring_resumes_without_redoing_rows(tmp_path, monkeypatch, capsys):
    module = __import__("nedo_lc.rollout", fromlist=["x"])
    monkeypatch.setitem(module.SETTINGS, "k10", (12, 10.0, 1.0, 0.0))
    train(load_config(None, EPISODES + ["steps=6"]), tmp_path / "a" / "x_s0", "cpu", quiet=True)
    args = ([tmp_path / "a" / "x_s0"], tmp_path / "sim", ["k10"], [5], "val")
    full = score(*args, batch=2, steps=6, device="cpu", safeguard=True)
    path = tmp_path / "sim" / "sim.csv"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:5]) + "\n")      # stopped after the 4 classical rows: no GD tuning
    calls = []
    real = module.rollout
    monkeypatch.setattr(module, "rollout", lambda *a, **k: calls.append(1) or real(*a, **k))
    resumed = score(*args, batch=2, steps=6, device="cpu", safeguard=True, resume=True)
    assert len(calls) == 2 and len(resumed) == 6
    assert [tuple(r[k] for k in module.FIELDS[:5]) for r in resumed] == [tuple(r[k] for k in module.FIELDS[:5]) for r in full]
    assert [round(r["undone"], 12) for r in resumed] == [round(r["undone"], 12) for r in full]
    calls.clear()
    score(*args, batch=2, steps=6, device="cpu", safeguard=True, resume=True)
    assert not calls and "already done" in capsys.readouterr().out


def test_scores_per_time_step_agree_with_the_table_and_classical_solvers_can_be_left_out(tmp_path, monkeypatch):
    module = __import__("nedo_lc.rollout", fromlist=["x"])
    monkeypatch.setitem(module.SETTINGS, "k10", (12, 10.0, 1.0, 0.0))
    train(load_config(None, EPISODES + ["steps=6"]), tmp_path / "a" / "x_s0", "cpu", quiet=True)
    rows = score([tmp_path / "a" / "x_s0"], tmp_path / "sim", ["k10"], [5], "val", batch=1, steps=12, device="cpu",
                 classical=False)
    assert [r["solver"] for r in rows] == ["learned"]
    steps = [line.split(",") for line in (tmp_path / "sim" / "steps.csv").read_text().splitlines()]
    assert steps[0] == list(module.STEP_FIELDS) and [s[5] for s in steps[1:]] == ["6", "12"]
    assert min(float(s[6]) for s in steps[1:]) == pytest.approx(rows[0]["undone"])     # one start: lower median


def test_out_of_shape_episode_is_thrown_away_when_the_step_ends():
    cfg = load_config(None, EPISODES + ["horizons=[4]", "iteration_budgets=[2]", "pool_size=1", "batch_size=1"])
    pool = EpisodePool(cfg, LearnedOptimizer(width=16), torch.device("cpu"), torch.float64)
    for k in (1, 2):
        _, n, state = pool.batch()
        pool.advance(n * 5, state, torch.tensor([False]), k)
        assert (pool.rejected, pool.resets) == ((0, 1) if k == 1 else (1, 2))
    assert pool.n.norm(dim=-1).max() < 1.01


def test_bad_gradients_do_not_destroy_the_network(tmp_path, monkeypatch):
    batch, calls = EpisodePool.batch, []

    def poisoned(self):
        problem, n, state = batch(self)
        calls.append(1)
        if len(calls) == 3:
            problem.kappa = problem.kappa * torch.nan
        return problem, n, state

    monkeypatch.setattr(EpisodePool, "batch", poisoned)
    model = train(load_config(None, EPISODES + ["steps=6"]), tmp_path, "cpu", quiet=True)
    assert len(calls) == 6 and all(torch.isfinite(p).all() for p in model.parameters())


def test_tuned_gd_survives_the_simulation():
    hp = tune_gd_in_simulation(10, 12, 30.0, 1.0, steps=8)
    r = rollout(fixed_problem("test", 2, 12, 30.0, 1.0), lambda p, st: solve_gd(p, 10, **hp), 8, carry=False, score_every=4)
    assert not r["failed"].any()


def test_field_energy_is_zero_along_the_field_and_head_tail_symmetric():
    p = small()
    e = torch.zeros(p.batch, 1, 1, 3, dtype=torch.float64)
    e[..., 0] = 2.0
    with_field = Problem(p.n0, p.kappa, p.beta, p.kind, e.expand_as(p.n0))
    extra = lambda n: with_field.energy(n) - p.energy(n)
    along = torch.zeros_like(p.n0)
    along[..., 0] = 1.0
    across = along.roll(1, -1)
    nodes = p.n0.shape[1] * p.n0.shape[2]
    assert torch.allclose(extra(along), torch.zeros_like(p.kappa), atol=1e-9)
    assert torch.allclose(extra(across), p.kappa * 2.0 * nodes)          # |e|^2 / 2 per node
    assert torch.allclose(extra(-p.n0), extra(p.n0))
    assert (extra(p.n0) >= 0).all()


def test_display_field_switches_and_is_reproducible():
    f = display_field("val", 2, 32, 0.05, pixel=16, hold=5)
    assert torch.equal(f(3), display_field("val", 2, 32, 0.05, pixel=16, hold=5)(3))
    assert not torch.equal(f(3), display_field("test", 2, 32, 0.05, pixel=16, hold=5)(3))
    assert f(1).shape == (2, 32, 32, 3)
    assert torch.allclose(f(4).square().sum(-1), torch.tensor(0.05, dtype=torch.float64))
    assert (f(1)[:, :16, :16] == f(1)[:, :1, :1]).all()                  # one direction per pixel
    pixel = [f(s)[0, 0, 0] for s in range(1, 12)]
    changes = [s for s in range(10) if not torch.allclose(pixel[s], pixel[s + 1])]
    assert len(changes) == 2 and changes[1] - changes[0] == 5            # every `hold` steps
    cos = (pixel[changes[0]] @ pixel[changes[0] + 1] / 0.05).item()
    assert cos == pytest.approx(0.5)                                     # by 60 degrees


def test_field_keeps_the_crystal_moving():
    start = small()
    f = display_field("val", start.batch, start.n0.shape[1], 0.05, pixel=6)
    moved = {}
    for name, field in (("still", None), ("driven", f)):
        seen = []

        def solve(p, st):
            t = solve_lbfgs(p, 60, state=st)
            seen.append((t.n - p.n0).square().mean().item())
            return t
        assert not rollout(start, solve, 20, score_every=30, field=field)["failed"].any()
        moved[name] = sum(seen[-5:])
    assert moved["driven"] > 5 * moved["still"]


def test_training_episodes_get_a_field_that_switches_with_the_time_step():
    cfg = load_config(None, EPISODES + ["field_share=0.5", "pool_size=40", "horizons=[8]", "iteration_budgets=[1]",
                                        "batch_size=40", "field_pixel=[4, 4]", "field_hold=[2, 2]"])
    pool = EpisodePool(cfg, LearnedOptimizer(width=16), torch.device("cpu"), torch.float64)
    with_field = [i for i, s in enumerate(pool.slots) if s["field"]]
    assert 10 < len(with_field) < 30                                     # about half of them
    seen = []
    for k in range(1, 5):
        problem, n, state = pool.batch()
        assert torch.equal(problem.field, pool.field[pool.picked])
        strength = pool.field.square().sum(-1)
        for i, slot in enumerate(pool.slots):
            assert torch.allclose(strength[i], torch.tensor(slot["field"]["strength"] if slot["field"] else 0.0,
                                                            dtype=torch.float64))
        seen.append(pool.field.clone())
        pool.advance(n, state, torch.zeros(40, dtype=torch.bool), k)
    i = with_field[0]
    changed = [not torch.equal(a[i], b[i]) for a, b in zip(seen, seen[1:])]
    assert any(changed)
    assert not (seen[0][i] == seen[2][i]).all(-1).any()                  # after 2 steps every pixel has turned once
