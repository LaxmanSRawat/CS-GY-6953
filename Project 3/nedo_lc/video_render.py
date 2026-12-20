"""Draw a simulation file from nedo_lc.video as a 1920x1080 MP4 (needs ffmpeg and cairocffi)."""
import math
import os
import subprocess
from pathlib import Path

import cairocffi as cairo
import cv2
import numpy as np
import torch

W, H, FPS = 1920, 1080, 30
HOLD = 3                     # frames per time step: 10 time steps per second
INTRO, OUTRO = 60, 120       # frames held at the start and the end
BG = (0x19, 0x19, 0x19)
TEXT, MUTED, CRIT = "#efefef", "#9c9c9c", "#eb6263"
# Validated dark-mode categorical order; the reference is drawn in the text colour instead.
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"]
# Colour follows the solver, so the same solver has the same colour in every video.
COLOR_OF = {"Learned: ours": 0, "Gradient descent": 1, "L-BFGS": 2, "NeDO cloth model": 3,
            "Learned: AdamW": 4, "Learned: no memory": 5, "Learned: 3-step memory": 6}
FONT = "Inter"

IMG, GAP, X0, Y0 = 320, 20, 48, 150          # panel image size and grid origin
ROW = IMG + 80                               # image plus its label block
CHART = (1500, 170, 1872, 760)              # left, top, right, bottom of the plot area


def rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def text(ctx, s, x, y, size, color=TEXT, weight=cairo.FONT_WEIGHT_NORMAL, align="left"):
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, weight)
    ctx.set_font_size(size)
    w = ctx.text_extents(s)[4]
    ctx.set_source_rgb(*rgb(color))
    ctx.move_to(x - (w if align == "right" else w / 2 if align == "center" else 0), y)
    ctx.show_text(s)
    return w


def schlieren(n):
    with np.errstate(invalid="ignore", divide="ignore"):
        u = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        return (2 * u[..., 0] * u[..., 1]) ** 2


def panel_xy(i):
    return X0 + (i % 4) * (IMG + GAP), Y0 + (i // 4) * (ROW + 30)


def colors(titles):
    return [TEXT if t == "Reference" else SERIES[COLOR_OF[t]] for t in titles]


PCT = {-4: "≤0.01%", -3: "0.1%", -2: "1%", -1: "10%", 0: "100%", 1: "1,000%", 2: "10,000%"}


def fmt_pct(v):
    p = 100 * v
    return f"{p:.2f}%" if p < 1 else f"{p:.1f}%" if p < 10 else f"{p:,.0f}%"


def smooth(u, window=10):
    """Running median over the last `window` steps; a step that diverged stays infinite."""
    out = np.full_like(u, np.nan)
    for s in range(1, u.shape[1]):
        out[:, s] = np.median(u[:, max(1, s - window + 1): s + 1], axis=1)
    return out


class Renderer:
    def __init__(self, sim):
        self.d = d = torch.load(sim, weights_only=False)
        self.k = len(d["titles"])
        self.colors = colors(d["titles"])
        u = d["undone"][1:, 1:]
        self.u = smooth(d["undone"])
        self.ylo, self.yhi = -4.0, 2.0          # 0.01% to 10,000%
        self.static = self.draw_static()

    def surface(self):
        s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        return s, cairo.Context(s)

    def to_array(self, s):
        s.flush()
        return np.ndarray((H, W, 4), np.uint8, s.get_data()).copy()

    def chart_x(self, step):
        l, _, r, _ = CHART
        return l + (r - l) * step / self.d["steps"]

    def chart_y(self, v):
        _, t, _, b = CHART
        y = (math.log10(max(v, 1e-12)) - self.ylo) / (self.yhi - self.ylo)
        return b - (b - t) * min(max(y, 0), 1)

    def draw_static(self):
        d = self.d
        s, c = self.surface()
        c.set_source_rgb(*[v / 255 for v in BG])
        c.paint()
        name = "Liquid crystal relaxing from a random start"
        text(c, name, X0, 62, 38, weight=cairo.FONT_WEIGHT_BOLD)
        text(c, f"Same start for every solver. Each one gets {d['budget']} iterations per time step "
                f"and carries its own result{' and memory' if d.get('carry_memory') else ''} forward.   Grid {d['grid']}x{d['grid']},  stiffness {d['kappa']:g}.",
             X0, 104, 21, MUTED)
        for i, (title, sub) in enumerate(zip(d["titles"], d["subtitles"])):
            x, y = panel_xy(i)
            c.set_source_rgb(*rgb(self.colors[i]))
            c.rectangle(x, y + IMG + 16, 14, 14)
            c.fill()
            text(c, title, x + 24, y + IMG + 30, 21, weight=cairo.FONT_WEIGHT_BOLD)
            text(c, sub, x, y + IMG + 58, 17, MUTED)
        # chart frame, axes and legend
        l, t, r, b = CHART
        text(c, "Share of each step left undone", l, t - 28, 21, weight=cairo.FONT_WEIGHT_BOLD)
        text(c, "Log scale, 10-step median. Red line = no progress.", l, t - 6, 16, MUTED)
        c.set_line_width(1)
        for p in range(math.ceil(self.ylo), math.floor(self.yhi) + 1):
            y = self.chart_y(10 ** p)
            c.set_source_rgba(1, 1, 1, 0.10)
            c.move_to(l, y)
            c.line_to(r, y)
            c.stroke()
            text(c, PCT[p], l - 8, y + 5, 14, MUTED, align="right")
            if p == 0:                                   # 100%: the solver made no progress
                c.set_source_rgba(*rgb(CRIT), 0.6)
                c.set_dash([3, 3])
                c.move_to(l, y)
                c.line_to(r, y)
                c.stroke()
                c.set_dash([])
        c.set_source_rgba(1, 1, 1, 0.35)
        c.move_to(l, b)
        c.line_to(r, b)
        c.stroke()
        for st in range(0, d["steps"] + 1, 30):
            text(c, str(st), self.chart_x(st), b + 22, 14, MUTED, align="center")
        text(c, "time step", (l + r) / 2, b + 46, 16, MUTED, align="center")
        for i, title in list(enumerate(d["titles"]))[1:]:
            yy = b + 86 + 26 * (i - 1)
            c.set_source_rgb(*rgb(self.colors[i]))
            c.set_line_width(3)
            c.move_to(l, yy - 6)
            c.line_to(l + 28, yy - 6)
            c.stroke()
            text(c, title, l + 38, yy, 16)
        text(c, "Brightness shows what a polarising microscope would see. Dark brushes meet at defects;",
             X0, 1000, 19, MUTED)
        text(c, "fewer defects means it has relaxed further. Paths can differ: what matters is how well each step is solved.",
             X0, 1028, 19, MUTED)
        return self.to_array(s)

    def frame(self, step):
        d = self.d
        base = self.static.copy()
        s = cairo.ImageSurface.create_for_data(memoryview(base.reshape(-1)), cairo.FORMAT_ARGB32, W, H)
        c = cairo.Context(s)
        for i in range(self.k):
            x, y = panel_xy(i)
            f = d["frames"][i, step].astype(np.float32)
            bad = not np.isfinite(f).all()
            if not bad:
                img = cv2.resize(schlieren(f), (IMG, IMG), interpolation=cv2.INTER_CUBIC)
                g = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                s.flush()
                base[y:y + IMG, x:x + IMG, :3] = g[..., None]
                s.mark_dirty()
            else:
                c.set_source_rgb(0.12, 0.08, 0.08)
                c.rectangle(x, y, IMG, IMG)
                c.fill()
                text(c, "x  Diverged", x + IMG / 2, y + IMG / 2 + 10, 30, CRIT, cairo.FONT_WEIGHT_BOLD, "center")
            c.set_source_rgb(*rgb(self.colors[i]))
            c.set_line_width(3)
            c.rectangle(x + 1.5, y + 1.5, IMG - 3, IMG - 3)
            c.stroke()
            v = self.u[i, step]
            if i == 0:
                label, col = "converged", MUTED
            elif bad:
                label, col = "x  diverged", CRIT
            elif step == 0:
                label, col = "", TEXT
            elif v > 1:
                label, col = f"x  {fmt_pct(v)} undone", CRIT
            else:
                label, col = f"{fmt_pct(v)} undone", TEXT
            text(c, label, x + IMG, y + IMG + 58, 17, col, align="right")
        # chart lines up to this step; reference last so it stays on top
        for i in range(1, self.k):
            e = self.u[i, 1: step + 1]
            c.set_source_rgb(*rgb(self.colors[i]))
            c.set_line_width(2.5)
            pts = [(self.chart_x(j + 1), self.chart_y(v)) for j, v in enumerate(e) if np.isfinite(v)]
            for j, p in enumerate(pts):
                (c.move_to if j == 0 else c.line_to)(*p)
            c.stroke()
            if pts and len(e) and np.isfinite(e[-1]):
                c.arc(*pts[-1], 5, 0, 2 * math.pi)
                c.fill()
            elif pts and len(e):               # mark where it diverged
                px, py = pts[-1]
                text(c, "x", px, py + 6, 20, CRIT, cairo.FONT_WEIGHT_BOLD, "center")
        text(c, f"time step {step:3d} / {d['steps']}", W - 48, 62, 28, align="right", weight=cairo.FONT_WEIGHT_BOLD)
        s.flush()
        return base

    def write(self, out):
        out = Path(out)
        tmp = out.with_name(out.stem + ".part.mp4")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
        ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        steps = self.d["steps"]
        for step in range(steps + 1):
            buf = self.frame(step).tobytes()
            n = HOLD + (INTRO if step == 0 else 0) + (OUTRO if step == steps else 0)
            for _ in range(n):
                ff.stdin.write(buf)
        ff.stdin.close()
        if ff.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        os.replace(tmp, out)


def render(sim, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Renderer(sim).write(out)
    print(f"wrote {out}")
