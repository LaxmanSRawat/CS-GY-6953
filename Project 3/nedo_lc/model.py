"""The learned optimizer, adapted from NeDO (github.com/zhojyu/nedo, Apache-2.0).

Same design and parameter names as NeDO's `LearnedOptimizer`, rewritten for batched regular grids, so
the released cloth weights can be loaded directly. Our additions: `history` (length of the gradient and
update history) and `scale_mode`, both for ablations.

At each iteration the network sees only the current gradient, previous gradients and previous updates.
It never sees the field n, the stiffness, or which energy is being minimised.
"""
import math
from dataclasses import dataclass

import torch
from torch import nn

MIN_LOG_SCALE = -20.0
SCALE_MODES = ("global", "per_node", "fixed")


def soft_clip(x):
    return 10.0 * torch.tanh(x / 10.0)


def rms(x):
    return x.square().mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-30)


class NormalizeBackward(torch.autograd.Function):
    """Identity forward; rescales each problem's gradient to unit norm backward.

    Without it, stiff problems (large energies) would dominate training."""

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, g):
        g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
        dims = tuple(range(1, g.ndim))
        peak = g.abs().amax(dim=dims, keepdim=True)
        g = g / torch.where(peak > 0, peak, 1.0)
        norm = g.square().sum(dim=dims, keepdim=True).sqrt()
        return g / torch.where(norm > 0, norm, 1.0)


def neighbor_mean(x):
    """Mean over the up/down/left/right neighbours that exist. x: (B, N, N, C)."""
    total = torch.zeros_like(x)
    count = torch.zeros_like(x[:1, :, :, :1])
    total[:, 1:] += x[:, :-1]
    total[:, :-1] += x[:, 1:]
    total[:, :, 1:] += x[:, :, :-1]
    total[:, :, :-1] += x[:, :, 1:]
    count[:, 1:] += 1
    count[:, :-1] += 1
    count[:, :, 1:] += 1
    count[:, :, :-1] += 1
    return total / count


class MeanGraphBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        x = x + self.projection(neighbor_mean(self.norm1(x)))
        return x + self.mlp(self.norm2(x))


@dataclass
class State:
    """What the optimizer remembers between iterations."""
    grads: torch.Tensor      # (B, N, N, 3*history) previous raw gradients, newest first
    updates: torch.Tensor    # (B, N, N, 3*history) previous updates / scale at that time, newest first
    log_scale: torch.Tensor  # (B, 1, 1, 3), or (B, N, N, 3) for per_node

    def where(self, mask, other):
        """Take `other` for the problems where mask (B,) is True."""
        m = mask[:, None, None, None]
        return State(*(torch.where(m, b, a) for a, b in
                       zip((self.grads, self.updates, self.log_scale),
                           (other.grads, other.updates, other.log_scale))))

    def detach(self):
        return State(self.grads.detach(), self.updates.detach(), self.log_scale.detach())


class LearnedOptimizer(nn.Module):
    def __init__(self, width=96, depth=1, history=1, scale_mode="global", initial_scale=1e-4):
        super().__init__()
        if scale_mode not in SCALE_MODES:
            raise ValueError(f"scale_mode must be one of {SCALE_MODES}, got {scale_mode!r}")
        self.width, self.depth, self.history = width, depth, history
        self.scale_mode, self.initial_scale = scale_mode, initial_scale
        self.input_encoder = nn.Sequential(nn.Linear(3 + 6 * history, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

    def hyperparameters(self):
        return dict(width=self.width, depth=self.depth, history=self.history,
                    scale_mode=self.scale_mode, initial_scale=self.initial_scale)

    def initial_state(self, n):
        B, N, M, _ = n.shape
        past = n.new_zeros(B, N, M, 3 * self.history, dtype=torch.float32)
        shape = (B, N, M, 3) if self.scale_mode == "per_node" else (B, 1, 1, 3)
        return State(past, past.clone(), past.new_full(shape, math.log(self.initial_scale)))

    def forward(self, gradient, state):
        """Return (update, new_state). Cost of one call is independent of the energy."""
        g = gradient.detach()
        scale = rms(g)                                   # normalise in the input precision, then cast
        g_now = (g / scale).float()
        past_grads = state.grads / scale.float()
        hidden = self.input_encoder(torch.cat(
            (soft_clip(g_now), soft_clip(past_grads), soft_clip(state.updates)), dim=-1))
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.output_norm(hidden)
        direction = NormalizeBackward.apply(torch.tanh(self.direction_head(hidden)))

        if self.scale_mode == "fixed":
            # Ablation: a constant step size that the network cannot change.
            log_scale = torch.full_like(state.log_scale, math.log(0.05))
        else:
            pooled = hidden if self.scale_mode == "per_node" else hidden.mean(dim=(1, 2), keepdim=True)
            change = 2.0 * torch.tanh(self.scale_head(pooled) / 2.0) - 1.0
            log_scale = (state.log_scale + NormalizeBackward.apply(change)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * direction

        if self.history:
            keep = 3 * self.history
            grads = torch.cat((g.float(), state.grads), -1)[..., :keep]
            updates = torch.cat((direction, state.updates), -1)[..., :keep]   # update / its own scale
        else:
            grads, updates = state.grads, state.updates
        return update, State(grads, updates, log_scale)


def load_nedo_cloth_weights(path):
    """Load a released NeDO cloth checkpoint into our network (for the transfer comparison)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]["network"]
    model = LearnedOptimizer(width=cfg["width"], depth=cfg["depth"], initial_scale=cfg["initial_scale"])
    model.load_state_dict(ckpt["network"])
    return model


def save_model(path, model, **extra):
    torch.save({"hyperparameters": model.hyperparameters(), "network": model.state_dict(), **extra}, path)


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = LearnedOptimizer(**ckpt["hyperparameters"])
    model.load_state_dict(ckpt["network"])
    return model.to(device).eval(), ckpt
