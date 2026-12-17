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
"""
from dataclasses import dataclass

import torch

ENERGIES = ("nematic", "polar")


@dataclass
class Problem:
    n0: torch.Tensor      # (B, N, N, 3) state at the previous time step, also the initial guess
    kappa: torch.Tensor   # (B,)
    beta: torch.Tensor    # (B,)
    kind: str = "nematic"

    def __post_init__(self):
        if self.kind not in ENERGIES:
            raise ValueError(f"kind must be one of {ENERGIES}, got {self.kind!r}")

    @property
    def batch(self):
        return self.n0.shape[0]

    def to(self, *args, **kwargs):
        return Problem(self.n0.to(*args, **kwargs), self.kappa.to(*args, **kwargs),
                       self.beta.to(*args, **kwargs), self.kind)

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
        return inertia + self.kappa * (elastic + self.beta * order)

    def value_and_grad(self, n):
        with torch.enable_grad():
            n = n.detach().requires_grad_(True)
            e = self.energy(n)
            g, = torch.autograd.grad(e.sum(), n)
        return e.detach(), g

    def lipschitz(self):
        """Rough curvature bound, used only to give gradient descent a sensible step unit."""
        return 1 + self.kappa * (8 + 2 * self.beta)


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
