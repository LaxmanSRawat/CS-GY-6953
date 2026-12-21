"""The physics: one large implicit gradient-flow step of an orientation field on a 2D grid.

Unknown: a 3-vector n_i at every node of an N x N grid (free boundary). We minimise

    G(n) = 1/2 sum_i |n_i - n0_i|^2  +  kappa * [ E_elastic(n) + beta/4 sum_i (|n_i|^2 - 1)^2 ]

kappa  (stiffness) = elastic constant * time step / grid spacing^2. Larger = harder to solve.
beta   (order)     = strength of the soft constraint |n| = 1.

E_elastic is a sum over neighbouring pairs (i, j):
  "nematic": ( |n_i|^4 + |n_j|^4 - 2 (n_i . n_j)^2 ) / 4
             This equals |Q_i - Q_j|^2 / 4 with Q = n n^T, so n and -n are the same state, as in a
             real nematic liquid crystal. It allows half-integer defects.
  "polar":   |n_i - n_j|^2 / 2
             Ordinary arrows (also the exchange energy of a magnet). Simpler; used as a control.
For unit vectors at a small angle t, both reduce to t^2 / 2.

An optional electric field e (a vector at every node) adds

    kappa * 1/2 sum_i ( |e_i|^2 |n_i|^2 - (n_i . e_i)^2 )

which is zero when n_i lies along e_i and never negative; n and -n still count as the same state. |e|^2 is
the field strength, and 1 / |e| is roughly the width, in nodes, of the wall between two field directions.
"""
import math
from dataclasses import dataclass

import torch

ENERGIES = ("nematic", "polar")


@dataclass
class Problem:
    n0: torch.Tensor      # (B, N, N, 3) state at the previous time step, also the initial guess
    kappa: torch.Tensor   # (B,)
    beta: torch.Tensor    # (B,)
    kind: str = "nematic"
    field: torch.Tensor = None   # (B, N, N, 3) electric field, or None

    def __post_init__(self):
        if self.kind not in ENERGIES:
            raise ValueError(f"kind must be one of {ENERGIES}, got {self.kind!r}")

    @property
    def batch(self):
        return self.n0.shape[0]

    def to(self, *args, **kwargs):
        return Problem(self.n0.to(*args, **kwargs), self.kappa.to(*args, **kwargs),
                       self.beta.to(*args, **kwargs), self.kind,
                       None if self.field is None else self.field.to(*args, **kwargs))

    def energy(self, n):
        """Total objective G for each problem in the batch, shape (B,)."""
        sq = (n * n).sum(-1)
        if self.kind == "nematic":
            def pair(a, b, sa, sb):
                return ((sa * sa + sb * sb - 2 * (a * b).sum(-1) ** 2) / 4).sum((1, 2))
        else:
            def pair(a, b, sa, sb):
                return ((a - b) ** 2).sum((1, 2, 3)) / 2
        elastic = (pair(n[:, 1:], n[:, :-1], sq[:, 1:], sq[:, :-1])
                   + pair(n[:, :, 1:], n[:, :, :-1], sq[:, :, 1:], sq[:, :, :-1]))
        order = ((sq - 1) ** 2).sum((1, 2)) / 4
        inertia = ((n - self.n0) ** 2).sum((1, 2, 3)) / 2
        total = elastic + self.beta * order
        if self.field is not None:
            along = (n * self.field).sum(-1)
            total = total + (self.field.square().sum(-1) * sq - along.square()).sum((1, 2)) / 2
        return inertia + self.kappa * total

    def value_and_grad(self, n):
        with torch.enable_grad():
            n = n.detach().requires_grad_(True)
            e = self.energy(n)
            g, = torch.autograd.grad(e.sum(), n)
        return e.detach(), g

    def lipschitz(self):
        """Rough curvature bound, used only to give gradient descent a sensible step unit."""
        field = 0 if self.field is None else self.field.square().sum(-1).amax((1, 2))
        return 1 + self.kappa * (8 + 2 * self.beta + field)


def random_field(batch, size, generator, device="cpu", dtype=torch.float32):
    """Independent random unit vectors: a quench from the disordered (isotropic) phase."""
    z = torch.randn(batch, size, size, 3, generator=generator, device=device, dtype=dtype)
    return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def log_uniform(batch, low, high, generator, device="cpu"):
    u = torch.rand(batch, generator=generator, device=device)
    return 10 ** (u * (high - low) + low)


# Seeds are kept far apart so that train, validation and test problems never overlap.
SPLIT_SEED = {"train": 0, "val": 1_000_000, "test": 2_000_000}


def fixed_problem(split, batch, size, kappa, beta, kind="nematic", dtype=torch.float64):
    """Reproducible validation/test problems. Always generated on CPU, so GPU type does not matter."""
    g = torch.Generator().manual_seed(SPLIT_SEED[split] + size)
    n0 = random_field(batch, size, g, dtype=dtype)
    return Problem(n0, torch.full((batch,), float(kappa), dtype=dtype),
                   torch.full((batch,), float(beta), dtype=dtype), kind)


def pixel_field(g, batch, size, strength, pixel=16, turn=60.0, hold=5, dtype=torch.float64, device="cpu"):
    """The electric field of a small display whose pixels keep switching: our counterpart to the moving
    body that keeps pushing NeDO's cloth.

    Returns field(s) for time step s = 1, 2, ..., shape (B, size, size, 3), squared length `strength`.
    Pixels are `pixel` nodes wide. Each one turns its field by `turn` degrees every `hold` time steps, with
    its own starting angle, sense of rotation and timing, so some pixels switch at every time step and walls
    keep forming between neighbours. The fields of one simulation share a random plane. `g` is the CPU
    generator all of this is drawn from."""
    u, v = torch.randn(2, batch, 1, 1, 3, generator=g, dtype=dtype)
    u = u / u.norm(dim=-1, keepdim=True)
    v = v - (v * u).sum(-1, keepdim=True) * u
    v = v / v.norm(dim=-1, keepdim=True)
    u, v = (math.sqrt(strength) * x.to(device) for x in (u, v))
    count = -(-size // pixel)
    first, sense, delay = (torch.randint(k, (batch, count, count), generator=g).to(device) for k in (360, 2, hold))

    def field(s):
        turns = (s - 1 + delay) // hold * (2 * sense - 1)
        angle = torch.deg2rad((first + turn * turns).to(dtype))
        angle = angle.repeat_interleave(pixel, 1).repeat_interleave(pixel, 2)[:, :size, :size, None]
        return angle.cos() * u + angle.sin() * v
    return field


def display_field(split, batch, size, strength, **kw):
    """Reproducible pixel_field for validation and test, with seeds away from the ones the random starts use."""
    return pixel_field(torch.Generator().manual_seed(SPLIT_SEED[split] + 500_000 + size), batch, size, strength, **kw)
