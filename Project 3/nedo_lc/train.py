"""Self-supervised training. No solved examples are needed: the loss is the energy after one update.

    python -m nedo_lc.train --config configs/base.yaml --out runs/base_s0 --set seed=0 horizon_max=120
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import yaml

from .model import LearnedOptimizer, State, load_nedo_cloth_weights, save_model
from .problem import SPLIT_SEED, Problem, display_field, fixed_problem, log_uniform, pixel_field, random_field
from .rollout import rollout
from .solvers import solve_learned

DEFAULTS = dict(
    kind="nematic", grid=32, log10_kappa=[-0.5, 1.5], log10_beta=[-0.5, 0.5],
    width=96, depth=1, history=1, scale_mode="global", initial_scale=1e-4, init_from=None,
    steps=8000, batch_size=8, optimizer="muon", lr=1e-3, weight_decay=1e-6, grad_clip=1.0,
    horizon_min=10, horizon_max=60, seed=0,
    val_every=1000, val_kappa=30.0, val_beta=1.0, val_batch=8, val_iterations=300,
    # NeDO-style training on short simulations. Off while `horizons` is empty.
    horizons=[],                     # episode lengths in time steps; a new one unlocks every horizon_unlock_steps
    horizon_caps={},                 # at most this many pool slots for a given length
    horizon_unlock_steps=5000, horizon_max_active=6,
    iteration_budgets=[10, 20, 30],  # iterations per time step, drawn once per episode
    budget_range=False,              # draw any whole number between the first and last budget instead
    pool_size=12,                    # episodes in play; batch_size of them train at each step
    lr_end=0.0,                      # the cosine schedule ends here
    dtype="float32",                 # precision of the physics; the network always runs in float32
    ckpt_every=0,                    # save a resume point this often (episodes only)
    field_share=0.0,                 # share of episodes with an electric field whose pixels keep switching
    log10_field=[-2.0, -1.0],        # its strength; pixel width in nodes, turn in degrees and time steps
    field_pixel=[6, 16], field_turn=[30, 90], field_hold=[2, 8],   # between turns: whole numbers in these ranges
)


def load_config(path=None, overrides=()):
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    for item in overrides:
        key, _, value = item.partition("=")
        cfg[key] = yaml.safe_load(value)
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    for key, default in DEFAULTS.items():            # YAML reads 1e-3 as text; convert to match defaults
        if isinstance(default, float):
            cfg[key] = float(cfg[key])
        elif isinstance(default, int) and not isinstance(default, bool):
            cfg[key] = int(cfg[key])
    if not 1 <= cfg["horizon_min"] <= cfg["horizon_max"]:
        raise ValueError("need 1 <= horizon_min <= horizon_max")
    return cfg


def pick_device(name=None):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def build_optimizers(model, cfg):
    args = dict(lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if cfg["optimizer"] == "adamw":
        return [torch.optim.AdamW(model.parameters(), **args)]
    if cfg["optimizer"] != "muon":
        raise ValueError("optimizer must be 'adamw' or 'muon'")
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError("optimizer=muon needs PyTorch 2.9 or newer; upgrade, or use --set optimizer=adamw")
    # As in NeDO: Muon for hidden matrices, AdamW for biases, norms and the two output layers.
    outputs = {id(p) for head in (model.direction_head, model.scale_head) for p in head[-1].parameters()}
    matrices = [p for p in model.parameters() if p.ndim == 2 and id(p) not in outputs]
    chosen = {id(p) for p in matrices}
    rest = [p for p in model.parameters() if id(p) not in chosen]
    return [torch.optim.Muon(matrices, adjust_lr_fn="match_rms_adamw", **args), torch.optim.AdamW(rest, **args)]


class Pool:
    """Problems being solved in parallel. Each is replaced after a random number of iterations."""

    def __init__(self, cfg, model, device):
        self.cfg, self.model, self.device = cfg, model, device
        self.g = torch.Generator(device=device).manual_seed(SPLIT_SEED["train"] + cfg["seed"])
        self.problem, self.left = self.sample()
        self.n = self.problem.n0.clone()
        self.state = model.initial_state(self.n)

    def batch(self):
        return self.problem, self.n, self.state

    def sample(self):
        c, B = self.cfg, self.cfg["batch_size"]
        n0 = random_field(B, c["grid"], self.g, self.device)
        kappa = log_uniform(B, *c["log10_kappa"], self.g, self.device)
        beta = log_uniform(B, *c["log10_beta"], self.g, self.device)
        left = torch.randint(c["horizon_min"], c["horizon_max"] + 1, (B,), generator=self.g, device=self.device)
        return Problem(n0, kappa, beta, c["kind"]), left

    def advance(self, n, state, failed, step=0):
        self.left = self.left - 1
        done = failed | (self.left <= 0)
        fresh, left = self.sample()                  # always drawn, so no GPU-to-CPU sync is needed
        m, p = done[:, None, None, None], self.problem
        self.problem = Problem(torch.where(m, fresh.n0, p.n0), torch.where(done, fresh.kappa, p.kappa),
                               torch.where(done, fresh.beta, p.beta), p.kind)
        self.left = torch.where(done, left, self.left)
        self.n = torch.where(m, fresh.n0, n)
        self.state = state.where(done, self.model.initial_state(self.n))


class EpisodePool:
    """NeDO's training problems: short simulations instead of single solves.

    Each slot holds one episode: a random start, stiffness and order strength, a number of time steps
    (`horizons`) and a number of iterations per time step (`iteration_budgets`). When a time step's
    iterations run out, the next one starts from the network's own result and the network's memory is
    kept. The memory is reset only when a new episode begins. As in NeDO, an episode is thrown away if its
    state is out of shape when a time step ends: more than 5% of the nodes longer than 4 (a healthy length is
    1; NeDO checks stretched mesh edges with the same numbers). Follows nedo/train/pool.py."""

    def __init__(self, cfg, model, device, dtype):
        self.cfg, self.model, self.device, self.dtype = cfg, model, device, dtype
        self.g = torch.Generator().manual_seed(SPLIT_SEED["train"] + cfg["seed"])
        P, N = cfg["pool_size"], cfg["grid"]
        if not 1 <= cfg["batch_size"] <= P:
            raise ValueError("need 1 <= batch_size <= pool_size")
        self.n0 = torch.zeros(P, N, N, 3, device=device, dtype=dtype)
        self.n = self.n0.clone()
        self.kappa, self.beta = (torch.ones(P, device=device, dtype=dtype) for _ in range(2))
        self.field = torch.zeros_like(self.n) if cfg["field_share"] else None
        self.state = model.initial_state(self.n)
        self.slots, self.picked, self.resets, self.rejected = [None] * P, None, 0, 0
        self.reset(range(P), 0)

    def available(self, step, slot):
        """Episode lengths a slot may draw now: the newest unlocked ones that have room."""
        c = self.cfg
        unlocked = len(c["horizons"])
        if c["horizon_unlock_steps"]:
            unlocked = min(1 + step // c["horizon_unlock_steps"], unlocked)
        window = c["horizons"][max(0, unlocked - c["horizon_max_active"]):unlocked]
        used = [s["horizon"] for i, s in enumerate(self.slots) if s and i != slot]
        return [h for h in window if used.count(h) < c["horizon_caps"].get(h, c["pool_size"])]

    def draw(self, options):
        return options[int(torch.randint(len(options), (), generator=self.g))]

    def reset(self, slots, step):
        slots, c = list(slots), self.cfg
        if not slots:
            return
        for i in slots:
            horizon, budgets = self.draw(self.available(step, i)), c["iteration_budgets"]
            budget = self.draw(range(budgets[0], budgets[-1] + 1) if c["budget_range"] else budgets)
            self.slots[i] = dict(horizon=horizon, steps_left=horizon, budget=budget, left=budget)
        k, where = len(slots), torch.tensor(slots, device=self.device)
        start = random_field(k, c["grid"], self.g).to(self.device, self.dtype)
        self.n0[where] = start
        self.n[where] = start
        self.kappa[where] = log_uniform(k, *c["log10_kappa"], self.g).to(self.device, self.dtype)
        self.beta[where] = log_uniform(k, *c["log10_beta"], self.g).to(self.device, self.dtype)
        self._store(where, self.model.initial_state(start))
        self.resets += k
        if self.field is not None:
            for i in slots:
                self.slots[i]["field"] = self.draw_field()
            self.set_field(slots)

    def draw_field(self):
        """Settings of one episode's switching field, or None. The seed fixes everything else about it."""
        c = self.cfg
        if torch.rand((), generator=self.g).item() >= c["field_share"]:
            return None
        whole = {k: self.draw(range(c[f"field_{k}"][0], c[f"field_{k}"][1] + 1)) for k in ("pixel", "turn", "hold")}
        return dict(whole, strength=log_uniform(1, *c["log10_field"], self.g).item(),
                    seed=int(torch.randint(2 ** 31, (), generator=self.g)))

    def set_field(self, slots):
        """Bring the field of these slots to their current time step."""
        for i in slots:
            slot, spec = self.slots[i], dict(self.slots[i]["field"] or {})
            if not spec:
                self.field[i] = 0
                continue
            g = torch.Generator().manual_seed(spec.pop("seed"))
            now = slot["horizon"] - slot["steps_left"] + 1
            self.field[i] = pixel_field(g, 1, self.cfg["grid"], dtype=self.dtype, **spec)(now)[0].to(self.device)

    def _store(self, where, state):
        for name in ("grads", "updates", "log_scale"):
            getattr(self.state, name)[where] = getattr(state, name)

    def batch(self):
        self.picked = torch.randperm(len(self.slots), generator=self.g)[:self.cfg["batch_size"]].tolist()
        w = torch.tensor(self.picked, device=self.device)
        s = self.state
        return (Problem(self.n0[w], self.kappa[w], self.beta[w], self.cfg["kind"],
                        None if self.field is None else self.field[w]), self.n[w],
                State(s.grads[w], s.updates[w], s.log_scale[w]))

    def advance(self, n, state, failed, step=0):
        w = torch.tensor(self.picked, device=self.device)
        self.n[w] = n
        self._store(w, state)
        out_of_shape = (n.square().sum(-1) > 4.0 ** 2).double().mean((1, 2)) > 0.05
        new_episode, next_step = [], []
        for i, (bad, bent) in zip(self.picked, torch.stack((failed, out_of_shape), 1).tolist()):
            slot = self.slots[i]
            slot["left"] -= 1
            if slot["left"] == 0:
                slot["steps_left"] -= 1
                slot["left"] = slot["budget"]
                next_step.append(i)
                bad = bad or bent
                self.rejected += bent
            if bad or slot["steps_left"] == 0:
                new_episode.append(i)
        moving = [i for i in next_step if i not in new_episode]
        if moving:
            m = torch.tensor(moving, device=self.device)
            self.n0[m] = self.n[m]                   # the memory in self.state is left as it is
            if self.field is not None:
                self.set_field(moving)
        self.reset(new_episode, step)

    def state_dict(self):
        s = self.state
        return dict(n0=self.n0, n=self.n, kappa=self.kappa, beta=self.beta, grads=s.grads, updates=s.updates,
                    log_scale=s.log_scale, slots=self.slots, resets=self.resets, rejected=self.rejected, rng=self.g.get_state(),
                    field=self.field)

    def load_state_dict(self, d):
        for name in ("n0", "n", "kappa", "beta"):
            setattr(self, name, d[name].to(self.device))
        self.state = State(*(d[k].to(self.device) for k in ("grads", "updates", "log_scale")))
        self.slots, self.resets, self.rejected = d["slots"], d["resets"], d["rejected"]
        self.g.set_state(d["rng"].cpu())
        self.field = None if d["field"] is None else d["field"].to(self.device)


def validate_simulation(model, cfg, device):
    """Share of each time step left undone in a small validation simulation, 20 iterations per step."""
    model.eval()
    start = fixed_problem("val", 4, cfg["grid"], 10.0, cfg["val_beta"], cfg["kind"]).to(device)
    r = rollout(start, lambda p, st: solve_learned(p, model, 20, state=st), steps=24, score_every=6, polish=80)
    out = {"val_sim_undone": r["undone"].nanmedian().item(), "val_sim_failed": r["failed"].double().mean().item()}
    if cfg["field_share"]:                           # the same with a switching field, at stiffness 30
        start = fixed_problem("val", 4, cfg["grid"], 30.0, cfg["val_beta"], cfg["kind"]).to(device)
        field = display_field("val", 4, cfg["grid"], 0.05, dtype=start.n0.dtype, device=device)
        r = rollout(start, lambda p, st: solve_learned(p, model, 20, state=st), steps=24, score_every=6, polish=300, field=field)
        out |= {"val_field_undone": r["undone"].nanmedian().item(), "val_field_failed": r["failed"].double().mean().item()}
    model.train()
    return out


def validate(model, cfg, device):
    """Median residual at several budgets on held-out problems, including far past the training horizon."""
    model.eval()
    problem = fixed_problem("val", cfg["val_batch"], cfg["grid"], cfg["val_kappa"], cfg["val_beta"], cfg["kind"])
    trace = solve_learned(problem.to(device), model, cfg["val_iterations"])
    model.train()
    r = trace.residual
    out = {f"val_res@{k}": r[k].median().item() for k in (30, 60, 150, 300) if k < len(r)}
    out["val_failed"] = (~torch.isfinite(r[-1]) | (r[-1] > 1)).float().mean().item()
    return out


def train(cfg, out, device=None, quiet=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    device = pick_device(device)
    torch.manual_seed(cfg["seed"])
    if cfg["init_from"]:
        model = load_nedo_cloth_weights(cfg["init_from"])
    else:
        model = LearnedOptimizer(cfg["width"], cfg["depth"], cfg["history"], cfg["scale_mode"], cfg["initial_scale"])
    model = model.to(device).train()
    optimizers = build_optimizers(model, cfg)
    schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(o, cfg["steps"], eta_min=cfg["lr_end"])
                 for o in optimizers]
    episodes = bool(cfg["horizons"])
    if (cfg["ckpt_every"] or cfg["dtype"] != "float32") and not episodes:
        raise ValueError("ckpt_every and dtype=float64 need episode training (set horizons)")
    pool = EpisodePool(cfg, model, device, getattr(torch, cfg["dtype"])) if episodes else Pool(cfg, model, device)
    log, seconds, first = [], 0.0, 1
    failures = torch.zeros((), device=device)
    ckpt = out / "checkpoint.pt"
    if cfg["ckpt_every"] and ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        if saved["config"] != cfg:
            raise ValueError(f"{ckpt} was made with different settings; use another folder")
        model.load_state_dict(saved["network"])
        for o, s, a, b in zip(optimizers, schedules, saved["optimizers"], saved["schedules"]):
            o.load_state_dict(a)
            s.load_state_dict(b)
        pool.load_state_dict(saved["pool"])
        log, seconds, first = saved["log"], saved["seconds"], saved["step"] + 1
        failures += saved["failures"]
        print(f"resumed at step {saved['step']}", flush=True)
    start = time.perf_counter()

    for step in range(first, cfg["steps"] + 1):
        problem, n, state = pool.batch()
        e_before, g = problem.value_and_grad(n)
        update, state = model(g, state)
        n_new = n + update
        energy = problem.energy(n_new)
        # Gradients flow through this one update only, as in NeDO; the past is treated as fixed.
        failed = ~torch.isfinite(energy) | (energy > 1e4 * e_before.clamp_min(1.0))
        loss = torch.where(failed, 0.0, energy).sum()
        for o in optimizers:
            o.zero_grad(set_to_none=True)
        loss.backward()
        if cfg["grad_clip"]:                         # 0 = off, as in NeDO
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        if episodes and not all(torch.stack([torch.isfinite(p.grad).all() for p in model.parameters()]).tolist()):
            failed = torch.ones_like(failed)         # as in NeDO: skip the update and replace these episodes
            for o in optimizers:
                o.zero_grad(set_to_none=True)
        for o, s in zip(optimizers, schedules):
            o.step()
            s.step()
        with torch.no_grad():
            pool.advance(n_new.detach(), state.detach(), failed, step)
            failures += failed.sum()

        if step % cfg["val_every"] == 0 or step == cfg["steps"]:
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds += time.perf_counter() - start   # training time only, validation excluded
            row = {"step": step, "train_seconds": round(seconds, 2), "train_failures": int(failures),
                   **validate(model, cfg, device), **(dict(rejected=pool.rejected, **validate_simulation(model, cfg, device)) if episodes else {})}
            log.append(row)
            (out / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
            if not quiet:
                print(" ".join(f"{k}={v:.2e}" if isinstance(v, float) and k.startswith("val_res") else f"{k}={v}"
                               for k, v in row.items())
                      + f" minutes_left={seconds / step * (cfg['steps'] - step) / 60:.0f}", flush=True)
            start = time.perf_counter()
        if cfg["ckpt_every"] and step % cfg["ckpt_every"] == 0 and step < cfg["steps"]:
            seconds += time.perf_counter() - start
            torch.save(dict(config=cfg, step=step, network=model.state_dict(), pool=pool.state_dict(),
                            optimizers=[o.state_dict() for o in optimizers],
                            schedules=[s.state_dict() for s in schedules], log=log, seconds=seconds,
                            failures=int(failures)), out / "checkpoint.tmp")
            os.replace(out / "checkpoint.tmp", ckpt)     # never leaves a half-written resume point
            start = time.perf_counter()

    # The FINAL model is kept, not the best on validation, so that runs stay comparable.
    save_model(out / "model.pt", model.cpu(), config=cfg)
    ckpt.unlink(missing_ok=True)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config")
    p.add_argument("--out", required=True)
    p.add_argument("--device")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = p.parse_args()
    train(load_config(a.config, a.set), a.out, a.device)


if __name__ == "__main__":
    main()
