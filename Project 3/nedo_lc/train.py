"""Self-supervised training. No solved examples are needed: the loss is the energy after one update.

    python -m nedo_lc.train --config configs/base.yaml --out runs/base_s0 --set seed=0 horizon_max=120
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from .model import LearnedOptimizer, load_nedo_cloth_weights, save_model
from .problem import SPLIT_SEED, Problem, fixed_problem, log_uniform, random_field
from .solvers import solve_learned

DEFAULTS = dict(
    kind="nematic", grid=32, log10_kappa=[-0.5, 1.5], log10_beta=[-0.5, 0.5],
    width=96, depth=1, history=1, scale_mode="global", initial_scale=1e-4, init_from=None,
    steps=8000, batch_size=8, optimizer="muon", lr=1e-3, weight_decay=1e-6, grad_clip=1.0,
    horizon_min=10, horizon_max=60, seed=0,
    val_every=1000, val_kappa=30.0, val_beta=1.0, val_batch=8, val_iterations=300,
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
        elif isinstance(default, int):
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

    def sample(self):
        c, B = self.cfg, self.cfg["batch_size"]
        n0 = random_field(B, c["grid"], self.g, self.device)
        kappa = log_uniform(B, *c["log10_kappa"], self.g, self.device)
        beta = log_uniform(B, *c["log10_beta"], self.g, self.device)
        left = torch.randint(c["horizon_min"], c["horizon_max"] + 1, (B,), generator=self.g, device=self.device)
        return Problem(n0, kappa, beta, c["kind"]), left

    def advance(self, n, state, failed):
        self.left = self.left - 1
        done = failed | (self.left <= 0)
        fresh, left = self.sample()                  # always drawn, so no GPU-to-CPU sync is needed
        m, p = done[:, None, None, None], self.problem
        self.problem = Problem(torch.where(m, fresh.n0, p.n0), torch.where(done, fresh.kappa, p.kappa),
                               torch.where(done, fresh.beta, p.beta), p.kind)
        self.left = torch.where(done, left, self.left)
        self.n = torch.where(m, fresh.n0, n)
        self.state = state.where(done, self.model.initial_state(self.n))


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
    schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(o, cfg["steps"]) for o in optimizers]
    pool = Pool(cfg, model, device)
    log, seconds = [], 0.0
    failures = torch.zeros((), device=device)
    start = time.perf_counter()

    for step in range(1, cfg["steps"] + 1):
        e_before, g = pool.problem.value_and_grad(pool.n)
        update, state = model(g, pool.state)
        n_new = pool.n + update
        energy = pool.problem.energy(n_new)
        # Gradients flow through this one update only, as in NeDO; the past is treated as fixed.
        failed = ~torch.isfinite(energy) | (energy > 1e4 * e_before.clamp_min(1.0))
        loss = torch.where(failed, 0.0, energy).sum()
        for o in optimizers:
            o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        for o, s in zip(optimizers, schedules):
            o.step()
            s.step()
        with torch.no_grad():
            pool.advance(n_new.detach(), state.detach(), failed)
            failures += failed.sum()

        if step % cfg["val_every"] == 0 or step == cfg["steps"]:
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds += time.perf_counter() - start   # training time only, validation excluded
            row = {"step": step, "train_seconds": round(seconds, 2), "train_failures": int(failures),
                   **validate(model, cfg, device)}
            log.append(row)
            (out / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
            if not quiet:
                print(" ".join(f"{k}={v:.2e}" if isinstance(v, float) and k.startswith("val_res") else f"{k}={v}"
                               for k, v in row.items()), flush=True)
            start = time.perf_counter()

    # The FINAL model is kept, not the best on validation, so that runs stay comparable.
    save_model(out / "model.pt", model.cpu(), config=cfg)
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
