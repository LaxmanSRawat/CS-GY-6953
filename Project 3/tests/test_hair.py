"""Fast checks of the hair physics, its training loop and its scoring. Run: python -m pytest -q"""
import torch

from nedo_lc.hair import RADIUS, fixed_hair
from nedo_lc.hair_eval import bench, rollout, sim_score
from nedo_lc.hair_train import HairEpisodePool, load_config, train
from nedo_lc.model import LearnedOptimizer
from nedo_lc.solvers import solve_gd, solve_hybrid, solve_lbfgs, solve_learned


def small(**kw):
    return fixed_hair("val", 3, kw.pop("strands", 6), kw.pop("nodes", 8), **kw)


def test_gradient_matches_finite_differences():
    p = small().problem()
    g = torch.Generator().manual_seed(1)
    x = p.n0 + 0.1 * torch.randn(p.n0.shape, generator=g, dtype=p.n0.dtype)
    d = torch.randn(x.shape, generator=g, dtype=x.dtype)
    _, grad = p.value_and_grad(x)
    numeric = (p.energy(x + 1e-6 * d) - p.energy(x - 1e-6 * d)) / 2e-6
    assert torch.allclose((grad * d).sum((1, 2, 3)), numeric, rtol=1e-6)


def test_roots_are_pinned():
    p = small().problem()
    _, grad = p.value_and_grad(p.n0)
    assert grad[:, :, 0].abs().max() == 0
    moved = p.n0.clone()
    moved[:, :, 0] += 5.0                            # moving a root changes nothing
    assert torch.allclose(p.energy(moved), p.energy(p.n0))


def test_straight_hanging_strand_has_only_gravity():
    # A strand of unit edges along the scalp normal, at rest, with no head contact: stretch and bend are 0.
    p = small(strands=1, nodes=5, gravity=0.0).problem()
    x = p.anchor[:, :, None] + torch.arange(5, dtype=p.n0.dtype)[None, None, :, None] * p.normal[:, :, None]
    terms = type(p)(x, p.anchor, p.normal, p.center, p.kappa, p.bend, p.gravity).terms(x)
    for name in ("inertia", "stretch", "bend", "head", "apart"):
        assert terms[name].abs().max() < 1e-9, name


def test_starts_outside_the_head_and_keeps_out():
    sim = small(kappa=300.0)
    for _ in range(10):
        p = sim.problem()
        sim.advance(solve_lbfgs(p, 60).n, p)
    center = sim.roots(sim.step)[2]
    assert (sim.x[:, :, 1:] - center[:, None, None]).norm(dim=-1).min() > RADIUS - 0.2


def test_every_solver_runs_and_lbfgs_converges():
    p = small().problem()
    model = LearnedOptimizer(width=16)
    assert solve_lbfgs(p, 200).residual[-1].max() < 1e-6
    for trace in (solve_gd(p, 20), solve_learned(p, model, 20), solve_learned(p, model, 20, safeguard=True),
                  solve_hybrid(p, model, 40, switch=10)):
        assert trace.residual.shape[1] == 3 and torch.isfinite(trace.residual[0]).all()


def test_rollout_scores_and_saves_frames():
    r = rollout(small(), lambda p, st: solve_lbfgs(p, 30, state=st), steps=6, score_every=3, trajectory=True)
    assert r["undone"].shape == (2, 3) and not r["failed"].any()
    assert r["frames"].shape == (3, 6, 6, 9, 3)       # B, steps, strands, nodes + head centre, xyz


def test_pool_episodes_move_on_and_reset():
    cfg = load_config(overrides=["strands=4", "nodes=6", "pool_size=3", "batch_size=3", "iteration_budgets=[1]",
                                 "horizons=[2]"])
    model = LearnedOptimizer(width=16)
    pool = HairEpisodePool(cfg, model, torch.device("cpu"), torch.float32)
    _, n, state = pool.batch()
    before = pool.sim.step.clone()
    pool.advance(n, state, torch.zeros(3, dtype=torch.bool))
    assert (pool.sim.step == before + 1).all()      # budget 1: every slot moved one time step on
    _, n, state = pool.batch()
    pool.advance(n, state, torch.zeros(3, dtype=torch.bool))
    assert pool.resets == 6                          # horizon 2: every episode ended and was replaced


def test_training_saves_a_model_and_resumes(tmp_path):
    over = ["strands=4", "nodes=6", "width=16", "steps=6", "val_every=3", "ckpt_every=3", "val_batch=2",
            "val_iterations=10", "optimizer=adamw", "pool_size=4", "batch_size=2"]
    train(load_config(overrides=over), tmp_path, "cpu", quiet=True)
    assert (tmp_path / "model.pt").exists() and not (tmp_path / "checkpoint.pt").exists()
    lc = tmp_path / "model.pt"                       # fine-tuning from one of our own models
    train(load_config(overrides=over + [f"init_from={lc}"]), tmp_path / "ft", "cpu", quiet=True)
    assert (tmp_path / "ft" / "model.pt").exists()


def test_scoring_writes_its_files(tmp_path):
    over = ["strands=4", "nodes=6", "width=16", "steps=2", "val_every=2", "ckpt_every=0", "val_batch=2",
            "val_iterations=10", "optimizer=adamw", "pool_size=2", "batch_size=2"]
    train(load_config(overrides=over), tmp_path / "hair" / "m_s0", "cpu", quiet=True)
    import nedo_lc.hair_eval as he
    he.BENCH["tiny"], he.SIM["tiny"] = (4, 6, 30.0, 0.1, 0.01), (4, 6, 30.0, 0.1, 0.01)
    bench([tmp_path / "hair" / "m_s0"], tmp_path / "b", ["tiny"], batch=2, budgets=(10, 20))
    sim_score([tmp_path / "hair" / "m_s0"], tmp_path / "s", ["tiny"], budgets=(5,), batch=2, steps=6,
              save_trajectory=True)
    assert all((tmp_path / f).exists() for f in ("b/results.csv", "b/curves.pt", "s/sim.csv", "s/trajectories.pt"))
