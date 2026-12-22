"""The hair physics: one implicit time step of S hair strands on a moving head.

Unknown: the position x of every node, stored as a grid (B, S, M, 3): row s is strand s, column i is node i
along it, column 0 is the root. Neighbouring rows are neighbouring strands on the scalp, so the network's
up/down/left/right averaging sees both the strand and the hair next to it. With S = M = 32 this is the same
32 x 32 grid of 3-vectors as the liquid crystal, so the same network, solvers and cloth weights apply.

One backward-Euler time step (the "incremental potential", as in NeDO's cloth) minimises

    G(x) = 1/2 sum_i |x_i - xt_i|^2
         + kappa * [ 1/2 sum_edges (|e| - 1)^2                     stretching (rest length 1)
                   + bend/2 sum_joints |t_j - t_(j-1)|^2           bending (t = unit edge direction)
                   + 1/2 sum_i max(0, R - |x_i - c|)^2             the head, a sphere of radius R, centre c
                   + 1/2 sum_(s,i) max(0, d - |x_(s,i) - x_(s+1,i)|)^2 ]   neighbouring strands keep apart
         + gravity * sum_i z_i

over every node except the roots, which are pinned to the scalp. xt = x + damping * (x - x_previous) is
where the hair would go with no forces (its momentum). The first bending joint compares the first edge with
the scalp's normal, so a strand leaves the head at a fixed angle (a clamped root). Units: the segment length
is 1, and the time step, mass and stiffness are folded into kappa (stiffness) and gravity.

The head moves: it turns (shakes no), nods and sways, with random amplitudes, speeds and phases, so the hair
keeps being pushed, as NeDO's cloth is by a moving body. Some heads stay still.

Simplifications: no twisting (it needs a twist angle per edge, which this grid of 3-vectors cannot hold),
straight rest shape (no curls), the head is a sphere, strands only feel their two neighbours on the scalp,
and nodes are equally heavy.
"""
import math
from dataclasses import dataclass, fields

import torch

from .problem import SPLIT_SEED

RADIUS = 8.0          # head radius in segment lengths: a 32-node strand is about 4 head radii long
SPACING = 0.5         # neighbouring strands are pushed apart when nearer than this
OFFSET = 300_000      # keeps hair seeds away from the liquid-crystal ones inside each split's range


@dataclass
class HairProblem:
    n0: torch.Tensor       # (B, S, M, 3) xt: the momentum prediction, also the initial guess. Column 0 = roots
    anchor: torch.Tensor   # (B, S, 3) root positions at this time step
    normal: torch.Tensor   # (B, S, 3) direction each strand leaves the scalp
    center: torch.Tensor   # (B, 3) head centre
    kappa: torch.Tensor    # (B,) stiffness
    bend: torch.Tensor     # (B,) bending stiffness relative to stretching
    gravity: torch.Tensor  # (B,)
    kind: str = "hair"

    @property
    def batch(self):
        return self.n0.shape[0]

    def to(self, *args, **kwargs):
        return HairProblem(*(getattr(self, f.name).to(*args, **kwargs) for f in fields(self)[:-1]), self.kind)

    def full(self, x):
        """x with its roots pinned to the scalp. The roots get no gradient, so no solver can move them."""
        return torch.cat((self.anchor[:, :, None].to(x.dtype), x[:, :, 1:]), 2)

    def terms(self, x):
        """Each part of the energy separately, shape (B,) each, before kappa and gravity are applied."""
        x = self.full(x)
        free = x[:, :, 1:]
        e = x[:, :, 1:] - x[:, :, :-1]
        length = (e.square().sum(-1) + 1e-12).sqrt()
        t = torch.cat((self.normal[:, :, None].to(x.dtype), e / length[..., None]), 2)
        to_head = ((free - self.center[:, None, None].to(x.dtype)).square().sum(-1) + 1e-12).sqrt()
        gap = ((free[:, 1:] - free[:, :-1]).square().sum(-1) + 1e-12).sqrt()
        return dict(
            inertia=(free - self.n0[:, :, 1:]).square().sum((1, 2, 3)) / 2,
            stretch=(length - 1).square().sum((1, 2)) / 2,
            bend=(t[:, :, 1:] - t[:, :, :-1]).square().sum((1, 2, 3)) / 2,
            head=(RADIUS - to_head).clamp_min(0).square().sum((1, 2)) / 2,
            apart=(SPACING - gap).clamp_min(0).square().sum((1, 2)) / 2,
            height=free[..., 2].sum((1, 2)),
        )

    def energy(self, x):
        """Total objective G for each problem in the batch, shape (B,)."""
        p = self.terms(x)
        elastic = p["stretch"] + self.bend * p["bend"] + p["head"] + p["apart"]
        return p["inertia"] + self.kappa * elastic + self.gravity * p["height"]

    def value_and_grad(self, x):
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            e = self.energy(x)
            g, = torch.autograd.grad(e.sum(), x)
        return e.detach(), g

    def lipschitz(self):
        """Rough curvature bound, used only to give gradient descent a sensible step unit. Measured by power
        iteration at kappa 3 to 1000 and bend 0.03 to 0.3, the largest curvature is 0.6 to 0.7 of this, so
        the tuned step multipliers (0.5 to 4) bracket the stable limit."""
        return 1 + self.kappa * (8 + 4 * self.bend)

    def stretched(self, x, limit=4.0):
        """Share of edges longer than `limit` rest lengths: NeDO's out-of-shape test for mesh edges."""
        e = self.full(x)
        return ((e[:, :, 1:] - e[:, :, :-1]).norm(dim=-1) > limit).double().mean((1, 2))


def _rotation(axis, angle):
    """Rotation matrices (B, 3, 3) about a fixed axis ('x' or 'z') by angles (B,)."""
    c, s = angle.cos(), angle.sin()
    one, zero = torch.ones_like(c), torch.zeros_like(c)
    rows = ((one, zero, zero), (zero, c, -s), (zero, s, c)) if axis == "x" else \
           ((c, -s, zero), (s, c, zero), (zero, zero, one))
    return torch.stack([torch.stack(r, -1) for r in rows], -2)


@dataclass
class HairSim:
    """A batch of hair simulations between time steps. Every field has the batch first."""
    x: torch.Tensor        # (B, S, M, 3) positions after the last time step
    x_prev: torch.Tensor   # (B, S, M, 3) positions one step before
    scalp: torch.Tensor    # (B, S, 3) root directions in the head's own frame (unit vectors)
    kappa: torch.Tensor    # (B,)
    bend: torch.Tensor     # (B,)
    gravity: torch.Tensor  # (B,)
    damping: torch.Tensor  # (B,) share of the velocity kept from one step to the next
    motion: torch.Tensor   # (B, 12) amplitude, speed (radians per step) and phase of: turn, nod, sway in x, y
    step: torch.Tensor     # (B,) time steps done

    def to(self, *args, **kwargs):
        return HairSim(*(getattr(self, f.name).to(*args, **kwargs) for f in fields(self)))

    def take(self, index):
        return HairSim(*(getattr(self, f.name)[index] for f in fields(self)))

    def put(self, index, other):
        for f in fields(self):
            getattr(self, f.name)[index] = getattr(other, f.name)

    def pose(self, step):
        """Head centre (B, 3) and rotation (B, 3, 3) at time step `step` (a tensor (B,) or a number)."""
        m = self.motion
        s = torch.as_tensor(step, dtype=m.dtype, device=m.device).expand(m.shape[0])
        wave = m[:, 0::3] * torch.sin(m[:, 1::3] * s[:, None] + m[:, 2::3])       # (B, 4)
        rot = _rotation("z", wave[:, 0]) @ _rotation("x", wave[:, 1])
        center = torch.stack((wave[:, 2], wave[:, 3], torch.zeros_like(s)), -1)
        return center, rot

    def roots(self, step):
        center, rot = self.pose(step)
        normal = torch.einsum("bij,bsj->bsi", rot, self.scalp)
        return center[:, None] + RADIUS * normal, normal, center

    def problem(self):
        """The next time step as a HairProblem."""
        anchor, normal, center = self.roots(self.step + 1)
        xt = self.x + self.damping[:, None, None, None] * (self.x - self.x_prev)
        xt = torch.cat((anchor[:, :, None], xt[:, :, 1:]), 2)
        return HairProblem(xt, anchor, normal, center, self.kappa, self.bend, self.gravity)

    def advance(self, x, problem):
        """Accept x as the solution of `problem` (from self.problem()) and move one time step on."""
        self.x_prev, self.x = self.x, problem.full(x).to(self.x.dtype)
        self.step = self.step + 1


def log_uniform(n, low, high, g):
    return 10 ** (torch.rand(n, generator=g, dtype=torch.float64) * (high - low) + low)


def random_hair(batch, strands, nodes, g, kappa, bend, gravity, damping=0.98, still=0.2, wiggle=0.6,
                dtype=torch.float32, device="cpu"):
    """Random hair styles on randomly moving heads, drawn from the CPU generator g.

    kappa, bend, gravity: numbers, or (low, high) ranges of log10 to draw from. `still` is the share of heads
    that do not move. Each strand is a random walk from its root that drifts downwards; nearby strands share
    most of their randomness, like combed hair. Nodes that start inside the head are pushed out to its
    surface, which stretches some edges, so the first time step has real work to do."""
    def draw(v):
        return log_uniform(batch, *v, g) if isinstance(v, (tuple, list)) else torch.full((batch,), float(v), dtype=torch.float64)

    # Scalp: an arc over the top of the head, tilted backwards by a random angle (where the parting sits).
    tilt = torch.deg2rad(torch.rand(batch, generator=g, dtype=torch.float64) * 50 + 10)
    side = torch.deg2rad(torch.linspace(-80, 80, strands, dtype=torch.float64))
    up = torch.stack((torch.zeros_like(tilt), -tilt.sin(), tilt.cos()), -1)                # (B, 3)
    scalp = side.sin()[None, :, None] * torch.tensor([1.0, 0, 0], dtype=torch.float64) + side.cos()[None, :, None] * up[:, None]

    # Head motion: turn up to 60 degrees, nod up to 25, sway up to 3 segment lengths; periods of 20 to 80 steps.
    u = lambda *shape: torch.rand(*shape, generator=g, dtype=torch.float64)
    amp = u(batch, 4) * torch.tensor([math.radians(60), math.radians(25), 3.0, 3.0], dtype=torch.float64)
    amp = amp * (u(batch, 1) >= still)
    speed = 2 * math.pi / (20 + 60 * u(batch, 4))
    phase = 2 * math.pi * u(batch, 4)
    motion = torch.stack((amp, speed, phase), -1).reshape(batch, 12)

    sim = HairSim(None, None, scalp, draw(kappa), draw(bend), draw(gravity),
                  torch.full((batch,), float(damping), dtype=torch.float64), motion, torch.zeros(batch, dtype=torch.float64))
    anchor, normal, center = sim.roots(0)

    noise = torch.randn(batch, strands, nodes - 1, 3, generator=g, dtype=torch.float64)
    shared = torch.nn.functional.avg_pool1d(noise.permute(0, 2, 3, 1).reshape(-1, 1, strands), 7, 1, 3,
                                            count_include_pad=False).reshape(batch, nodes - 1, 3, strands).permute(0, 3, 1, 2)
    noise = 0.8 * shared / shared.std() + 0.2 * noise
    down = torch.tensor([0.0, 0.0, -0.35], dtype=torch.float64)
    t, points = normal, [anchor]
    for i in range(nodes - 1):
        t = t + wiggle * noise[:, :, i] + down
        t = t / t.norm(dim=-1, keepdim=True)
        points.append(points[-1] + t)
    x = torch.stack(points, 2)
    d = x - center[:, None, None]
    r = d.norm(dim=-1, keepdim=True)
    x = torch.where(r < RADIUS + 0.05, center[:, None, None] + (RADIUS + 0.05) * d / r, x)
    x[:, :, 0] = anchor
    sim.x, sim.x_prev = x, x.clone()
    return sim.to(device=device, dtype=dtype)


def fixed_hair(split, batch, strands=32, nodes=32, kappa=30.0, bend=0.1, gravity=0.01, still=0.0,
               dtype=torch.float64):
    """Reproducible validation/test simulations. Always generated on CPU, so the GPU type does not matter."""
    g = torch.Generator().manual_seed(SPLIT_SEED[split] + OFFSET + 1000 * strands + nodes)
    return random_hair(batch, strands, nodes, g, kappa, bend, gravity, still=still, dtype=dtype)
