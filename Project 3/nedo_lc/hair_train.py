"""Self-supervised training on hair: NeDO's recipe (as in S01) on the physics of nedo_lc/hair.py.

    python -m nedo_lc.hair_train --config configs/hair.yaml --out runs/hair/scratch_s0
    python -m nedo_lc.hair_train --config configs/hair.yaml --out runs/hair/ft_cloth_s0 --set init_from=cloth
    python -m nedo_lc.hair_train --config configs/hair.yaml --out runs/hair/ft_lc_s0 \
        --set init_from=runs/nedo/nedo_full_s0/model.pt

Training problems are short hair simulations on randomly moving heads, as NeDO trains on cloth simulations:
each episode lasts 1 to 128 time steps (longer ones unlock as training goes on), with 10, 20 or 30 iterations
per step. The next step starts from the network's own result and the network's memory is kept until the
episode ends. The loss is the energy after one update, with gradients through that update only. As in NeDO,
an episode is thrown away when more than 5% of its edges are over 4 rest lengths at the end of a time step,
and an update with a non-finite gradient is skipped.

init_from: empty = from scratch; "cloth" = NeDO's released cloth weights (external/nedo, see the README);
or the path of one of our model.pt files (for example a liquid-crystal model) to fine-tune from.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import yaml

from .hair import OFFSET, fixed_hair, random_hair
from .model import LearnedOptimizer, State, load_model, load_nedo_cloth_weights, save_model
from .problem import SPLIT_SEED
from .solvers import solve_learned
from .train import build_optimizers, pick_device

CLOTH = "external/nedo/checkpoints/2026-12-05.pt"
DEFAULTS = dict(
    kind="hair", strands=32, nodes=32,
    log10_kappa=[1.0, 3.0], log10_bend=[-1.5, -0.5], log10_gravity=[-2.5, -1.5], damping=0.98, still=0.2,
    width=96, depth=1, history=1, scale_mode="global", initial_scale=1e-4, init_from=None,
    steps=40000, batch_size=8, optimizer="muon", lr=3e-4, lr_end=1e-6, weight_decay=1e-6, grad_clip=0.0, seed=0,
    horizons=[1, 2, 4, 8, 16, 32, 64, 128], horizon_caps={32: 2, 64: 2, 128: 2}, horizon_unlock_steps=2500,
    horizon_max_active=6, iteration_budgets=[10, 20, 30], pool_size=12, dtype="float32",
    val_every=2000, ckpt_every=2000, val_kappa=300.0, val_bend=0.1, val_gravity=0.01, val_batch=8,
    val_iterations=300,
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
    return cfg


def initial_model(cfg):
    """From scratch, from NeDO's cloth weights, or from one of our saved models."""
    source = cfg["init_from"]
    if not source:
        return LearnedOptimizer(cfg["width"], cfg["depth"], cfg["history"], cfg["scale_mode"], cfg["initial_scale"])
    if source == "cloth":
        return load_nedo_cloth_weights(CLOTH)
    return load_model(source)[0]


class HairEpisodePool:
    """NeDO's training problems for hair: `pool_size` short simulations, `batch_size` of them trained per step.
    Follows train.EpisodePool, with a HairSim in place of the crystal's state."""

    def __init__(self, cfg, model, device, dtype):
        self.cfg, self.model, self.device, self.dtype = cfg, model, device, dtype
        self.g = torch.Generator().manual_seed(SPLIT_SEED["train"] + OFFSET + cfg["seed"])
        P = cfg["pool_size"]
        if not 1 <= cfg["batch_size"] <= P:
            raise ValueError("need 1 <= batch_size <= pool_size")
        self.sim = self.draw_sims(P)
        self.problem = self.sim.problem()
        self.n = self.problem.n0.clone()
        self.state = model.initial_state(self.n)
        self.slots, self.picked, self.resets, self.rejected = [None] * P, None, 0, 0
        self.reset(range(P), 0)

    def draw_sims(self, k):
        c = self.cfg
        return random_hair(k, c["strands"], c["nodes"], self.g, c["log10_kappa"], c["log10_bend"], c["log10_gravity"],
                           c["damping"], c["still"], dtype=self.dtype).to(self.device)

    def available(self, step, slot):
        """Episode lengths a slot may draw now: the newest unlocked ones that have room."""
        c = self.cfg
        unlocked = min(1 + step // c["horizon_unlock_steps"], len(c["horizons"])) if c["horizon_unlock_steps"] \
            else len(c["horizons"])
        window = c["horizons"][max(0, unlocked - c["horizon_max_active"]):unlocked]
        used = [s["horizon"] for i, s in enumerate(self.slots) if s and i != slot]
        caps = {int(k): v for k, v in c["horizon_caps"].items()}
        return [h for h in window if used.count(h) < caps.get(h, c["pool_size"])]

    def draw(self, options):
        return options[int(torch.randint(len(options), (), generator=self.g))]

    def reset(self, slots, step):
        slots = list(slots)
        if not slots:
            return
        for i in slots:
            horizon, budget = self.draw(self.available(step, i)), self.draw(self.cfg["iteration_budgets"])
            self.slots[i] = dict(horizon=horizon, steps_left=horizon, budget=budget, left=budget)
        where = torch.tensor(slots, device=self.device)
        self.sim.put(where, self.draw_sims(len(slots)))
        self.refresh(where)
        self.state.grads[where], self.state.updates[where], self.state.log_scale[where] = \
            (getattr(self.model.initial_state(self.n[where]), k) for k in ("grads", "updates", "log_scale"))
        self.resets += len(slots)

    def refresh(self, where):
        """Set up the next time step of these slots; the iterate starts at the momentum prediction."""
        p = self.sim.take(where).problem()
        for name in ("n0", "anchor", "normal", "center", "kappa", "bend", "gravity"):
            getattr(self.problem, name)[where] = getattr(p, name)
        self.n[where] = p.n0

    def batch(self):
        self.picked = torch.randperm(len(self.slots), generator=self.g)[:self.cfg["batch_size"]].tolist()
        w = torch.tensor(self.picked, device=self.device)
        p, s = self.problem, self.state
        sub = type(p)(*(getattr(p, k)[w] for k in ("n0", "anchor", "normal", "center", "kappa", "bend", "gravity")))
        return sub, self.n[w], State(s.grads[w], s.updates[w], s.log_scale[w])

    def advance(self, n, state, failed, step=0):
        w = torch.tensor(self.picked, device=self.device)
        self.n[w] = n
        for k in ("grads", "updates", "log_scale"):
            getattr(self.state, k)[w] = getattr(state, k)
        sub = type(self.problem)(*(getattr(self.problem, k)[w] for k in
                                   ("n0", "anchor", "normal", "center", "kappa", "bend", "gravity")))
        out_of_shape = sub.stretched(n) > 0.05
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
        if moving:                                   # the memory in self.state is left as it is
            m = torch.tensor(moving, device=self.device)
            sim, p = self.sim.take(m), self.sim.take(m).problem()
            sim.advance(self.n[m], p)
            self.sim.put(m, sim)
            self.refresh(m)
        self.reset(new_episode, step)

    def state_dict(self):
        s = self.state
        return dict(sim=self.sim.__dict__, problem=self.problem.__dict__, n=self.n, grads=s.grads, updates=s.updates,
                    log_scale=s.log_scale, slots=self.slots, resets=self.resets, rejected=self.rejected,
                    rng=self.g.get_state())

    def load_state_dict(self, d):
        for k, v in d["sim"].items():
            setattr(self.sim, k, v.to(self.device))
        for k, v in d["problem"].items():
            setattr(self.problem, k, v.to(self.device) if torch.is_tensor(v) else v)
        self.n = d["n"].to(self.device)
        self.state = State(*(d[k].to(self.device) for k in ("grads", "updates", "log_scale")))
        self.slots, self.resets, self.rejected = d["slots"], d["resets"], d["rejected"]
        self.g.set_state(d["rng"].cpu())


def validate(model, cfg, device):
    """Residual after several budgets on the first step of validation simulations, and the share left undone
    in short validation simulations (20 iterations per step, memory carried)."""
    from .hair_eval import rollout
    model.eval()
    args = (cfg["strands"], cfg["nodes"], cfg["val_kappa"], cfg["val_bend"], cfg["val_gravity"])
    problem = fixed_hair("val", cfg["val_batch"], *args).problem().to(device)
    r = solve_learned(problem, model, cfg["val_iterations"]).residual
    out = {f"val_res@{k}": r[k].median().item() for k in (30, 60, 150, 300) if k < len(r)}
    out["val_failed"] = (~torch.isfinite(r[-1]) | (r[-1] > 1)).float().mean().item()
    sim = rollout(fixed_hair("val", 4, *args).to(device), lambda p, st: solve_learned(p, model, 20, state=st),
                  steps=24, score_every=6, polish=150)
    out |= {"val_sim_undone": sim["undone"].nanmedian().item(), "val_sim_failed": sim["failed"].double().mean().item()}
    model.train()
    return out


def train(cfg, out, device=None, quiet=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    device = pick_device(device)
    torch.manual_seed(cfg["seed"])
    model = initial_model(cfg).to(device).train()
    optimizers = build_optimizers(model, cfg)
    schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(o, cfg["steps"], eta_min=cfg["lr_end"]) for o in optimizers]
    pool = HairEpisodePool(cfg, model, device, getattr(torch, cfg["dtype"]))
    log, seconds, first = [], 0.0, 1
    failures = torch.zeros((), device=device)
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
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
    if not log:                                      # the starting point, so fine-tuning curves start somewhere
        log.append({"step": 0, "train_seconds": 0.0, "train_failures": 0, "rejected": 0, **validate(model, cfg, device)})
    start = time.perf_counter()

    for step in range(first, cfg["steps"] + 1):
        problem, n, state = pool.batch()
        e_before, g = problem.value_and_grad(n)
        update, state = model(g, state)
        n_new = n + update.to(n.dtype)
        energy = problem.energy(n_new)
        # Gradients flow through this one update only, as in NeDO; the past is treated as fixed.
        failed = ~torch.isfinite(energy) | (energy - e_before > 1e4 * e_before.abs().clamp_min(1.0))
        loss = torch.where(failed, 0.0, energy).sum()
        for o in optimizers:
            o.zero_grad(set_to_none=True)
        loss.backward()
        if cfg["grad_clip"]:                         # 0 = off, as in NeDO
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        if not all(torch.stack([torch.isfinite(p.grad).all() for p in model.parameters()]).tolist()):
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
                   "rejected": pool.rejected, **validate(model, cfg, device)}
            log.append(row)
            (out / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
            if not quiet:
                print(" ".join(f"{k}={v:.2e}" if isinstance(v, float) and k.startswith("val_") else f"{k}={v}"
                               for k, v in row.items())
                      + f" minutes_left={seconds / (step - first + 1) * (cfg['steps'] - step) / 60:.0f}", flush=True)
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
    if (Path(a.out) / "model.pt").exists():
        print(f"{a.out} is finished; skipping", flush=True)
        return
    train(load_config(a.config, a.set), a.out, a.device)


if __name__ == "__main__":
    main()
