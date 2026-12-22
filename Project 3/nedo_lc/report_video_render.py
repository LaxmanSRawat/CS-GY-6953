"""Draw the two report videos from the files written by `report_video simulate` (matplotlib and ffmpeg)."""
import csv
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .hair import RADIUS  # noqa: E402
from .report_video import SIMS, failure_step  # noqa: E402
from .video import schlieren  # noqa: E402

FPS = 30
INK, MUTED, BAD = "#1b1b1b", "#5f5f5f", "#b3261e"
BLUE, ORANGE, GREEN, PINK, OCHRE = "#2a78d6", "#e76624", "#00a888", "#e24d8b", "#d28e05"
plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]

SYSTEMS = {
    "crystal": {
        "hold": 6,                      # video frames per time step
        "title": "Liquid crystal in a switching display",
        "intro": [
            "This is a simulated liquid crystal, the material inside LCD screens.",
            "Each picture shows it as a polarising microscope would: brightness depends on which way the molecules point.",
            "An electric field keeps switching in square pixels, so the molecules never stop turning.",
            "",
            "To move the simulation forward one time step, a solver must find the arrangement with the lowest energy.",
            "Every solver gets only 20 attempts (iterations) per time step. We measure how much of the job it leaves undone:",
            "0% means the time step was solved fully, 100% means no progress at all.",
        ],
        "parts": [
            ("Part 1: same start, same field, 20 iterations per time step",
             [("lbfgs", "L-BFGS", "a standard classical solver", GREEN),
              ("gd", "Gradient descent", "classical, tuned for this task", ORANGE),
              ("field", "Learned solver (ours)", "a small neural network, trained with switching fields", BLUE)], False),
            ("Part 2: where the learned solver can fail",
             [("nofield", "Trained without a field", "the same network, never shown a switching field", PINK),
              ("nofield_safe", "Same network + safety check", "undoes any step that raises the energy", OCHRE),
              ("field", "Trained with switching fields", "the learned solver from part 1", BLUE)], True),
        ],
        "table": ("results/field_s02b/f30/sim.csv", "f30", "20",
                  [("L-BFGS", "L-BFGS", "-"), ("Gradient descent", "tuned GD", "-"),
                   ("Learned, trained with switching fields", "learned", "field/nedo_field"),
                   ("Learned, trained without a field", "learned", "nedo/nedo_full"),
                   ("Learned, without a field + safety check", "safeguard", "nedo/nedo_full")]),
        "closing": "When there is no field and the crystal settles down, L-BFGS becomes the better solver.\n"
                   "Repeating the runs on another computer, the network trained with switching fields blew up in 1 of 24 simulations.",
    },
    "hair": {
        "hold": 2,
        "title": "Hair on a moving head",
        "intro": [
            "This is simulated hair: 32 strands on a head that turns, nods and sways.",
            "Strands resist stretching and bending, fall under gravity, and are pushed out of the head and off their neighbours.",
            "",
            "To move the simulation forward one time step, a solver must find the hair positions with the lowest energy.",
            "Every solver gets only 20 attempts (iterations) per time step. We measure how much of the job it leaves undone:",
            "0% means the time step was solved fully, 100% means no progress at all.",
        ],
        "parts": [
            ("Part 1: same start, same head motion, 20 iterations per time step",
             [("lbfgs", "L-BFGS", "a standard classical solver", GREEN),
              ("gd", "Gradient descent", "classical, tuned for this task", ORANGE),
              ("scratch", "Learned solver (ours)", "a small neural network, trained on hair", BLUE)], False),
            ("Part 2: learned solvers that were never trained on hair",
             [("cloth_untrained", "Trained only on cloth", "NeDO's released network, used as it is", PINK),
              ("crystal_untrained", "Trained only on liquid crystal", "our crystal network, used as it is", OCHRE),
              ("scratch", "Trained on hair", "the learned solver from part 1", BLUE)], False),
        ],
        "table": ("results/hair/sim_h300/sim.csv", "h300", "20",
                  [("L-BFGS", "L-BFGS", "-"), ("Gradient descent", "tuned GD", "-"),
                   ("Learned, trained on hair from scratch", "learned", "hair/scratch"),
                   ("Learned, first trained on cloth, then hair", "learned", "hair/ft_cloth"),
                   ("Learned, first trained on crystal, then hair", "learned", "hair/ft_lc")]),
        "closing": "On stiffer hair with 60 iterations per time step, L-BFGS catches up with the learned solver.",
    },
}


def percent(v):
    v = 100 * v
    return "0%" if v < 0.005 else f"{v:.2f}%" if v < 1 else f"{v:.1f}%" if v < 10 else f"{v:,.0f}%"


class Movie:
    def __init__(self, out):
        self.out, self.frames = Path(out), 0
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1920x1080", "-r", str(FPS),
             "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags",
             "+faststart", str(self.out)], stdin=subprocess.PIPE)

    def add(self, fig, repeat=1):
        fig.canvas.draw()
        buf = bytes(fig.canvas.buffer_rgba())
        for _ in range(repeat):
            self.ff.stdin.write(buf)
        self.frames += repeat

    def now(self):
        s = self.frames / FPS
        return f"{int(s // 60)}:{s % 60:04.1f}"

    def close(self):
        self.ff.stdin.close()
        if self.ff.wait():
            raise RuntimeError("ffmpeg failed")


def page():
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="white")
    return fig


def intro(movie, spec):
    fig = page()
    fig.text(0.07, 0.80, spec["title"], fontsize=44, weight="bold", color=INK)
    for i, line in enumerate(spec["intro"]):
        fig.text(0.07, 0.68 - 0.062 * i, line, fontsize=23, color=INK)
    movie.add(fig, 12 * FPS)
    plt.close(fig)


def table_rows(spec):
    """Median over the 8 test simulations (and 3 training seeds), and how many simulations blew up."""
    path, setting, budget, wanted = spec["table"]
    rows = [r for r in csv.DictReader(open(path)) if r["setting"] == setting and r["budget"] == budget]
    out = []
    for name, solver, run in wanted:
        mine = [r for r in rows if r["solver"] == solver and (r["run"] == run or r["run"].rsplit("_s", 1)[0] == run)]
        undone = [float(r["undone"]) for r in mine]
        if solver in ("L-BFGS", "tuned GD"):                 # better memory choice, one row
            best = min(mine, key=lambda r: float(r["undone"]))
            out.append((name, percent(float(best["undone"])), f"{round(8 * float(best['failed']))} of 8"))
        else:
            out.append((name, f"{percent(min(undone))} to {percent(max(undone))}",
                        f"{sum(round(8 * float(r['failed'])) for r in mine)} of {8 * len(mine)}"))
    return out


def closing(movie, spec):
    fig = page()
    fig.text(0.07, 0.86, "Scores over all 8 test simulations", fontsize=38, weight="bold", color=INK)
    fig.text(0.07, 0.80, "The video shows single simulations. These are the numbers in our report, over 60 time steps each. "
             "Learned solvers: range over 3 trainings.", fontsize=20, color=MUTED)
    for x, head in ((0.07, "Solver"), (0.52, "Left undone per time step"), (0.78, "Simulations that blew up")):
        fig.text(x, 0.70, head, fontsize=22, weight="bold", color=INK)
    for i, row in enumerate(table_rows(spec)):
        for x, cell in zip((0.07, 0.52, 0.78), row):
            fig.text(x, 0.63 - 0.07 * i, cell, fontsize=22, color=INK)
    fig.text(0.07, 0.235, spec["closing"], fontsize=22, color=INK, va="top", linespacing=1.6)
    fig.text(0.07, 0.10, "Code and report: github.com/LaxmanSRawat/CS-GY-6953 (Project 3)", fontsize=20, color=MUTED)
    movie.add(fig, 10 * FPS)
    plt.close(fig)


def part(movie, system, spec, heading, solvers, pick_failure, stills):
    data = [torch.load(SIMS / f"report_{system}_{key}.pt", weights_only=True) for key, *_ in solvers]
    index = 0
    if pick_failure:                                          # the first test simulation in which one blows up
        bad = data[0]["failed"].nonzero().flatten().tolist()
        index = bad[0] if bad else 0
    undone = [d["undone"][:, index].numpy() for d in data]
    failed = [int(failure_step(d["undone"])[index]) for d in data]
    steps = len(undone[0])
    fig = page()
    fig.text(0.04, 0.945, spec["title"], fontsize=30, weight="bold", color=INK)
    fig.text(0.04, 0.905, heading + f"   (test simulation {index + 1} of 8)", fontsize=20, color=MUTED)
    clock = fig.text(0.96, 0.945, "", fontsize=24, color=INK, ha="right")
    pictures, notes = [], []
    if system == "hair":
        pts = data[-1]["frames"][index].reshape(-1, 3)
        lo, hi = np.percentile(pts.numpy(), 1, axis=0), np.percentile(pts.numpy(), 99, axis=0)
        mid, half = (lo + hi) / 2, (hi - lo).max() / 2
        u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 30), np.linspace(0, np.pi, 16), indexing="ij")
        ball = RADIUS * np.stack((np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)))
    for i, (key, name, about, color) in enumerate(solvers):
        x = 0.04 + 0.315 * i
        fig.text(x, 0.855, name, fontsize=23, weight="bold", color=INK)
        fig.text(x, 0.825, about, fontsize=15.5, color=MUTED)
        fig.add_artist(plt.Rectangle((x, 0.813), 0.28, 0.005, color=color, transform=fig.transFigure))
        if system == "crystal":
            ax = fig.add_axes((x, 0.355, 0.28, 0.445))
            ax.set_axis_off()
            ax.set_anchor("W")
            pictures.append((ax, ax.imshow(np.zeros((64, 64)), cmap="gray", vmin=0, vmax=1, interpolation="bicubic")))
        else:
            ax = fig.add_axes((x, 0.355, 0.28, 0.45), projection="3d", computed_zorder=False)
            for set_lim, m in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid):
                set_lim(m - half, m + half)
            ax.set_box_aspect((1, 1, 1), zoom=1.4)
            ax.view_init(elev=8, azim=-60)
            ax.set_axis_off()
            strands = data[i]["frames"].shape[2]
            pictures.append((ax, [ax.plot([], [], [], color="#5b3a1e", lw=1.6, zorder=2, clip_on=False)[0] for _ in range(strands)]))
        notes.append(fig.text(x, 0.318, "", fontsize=20, color=INK))
    chart = fig.add_axes((0.085, 0.075, 0.70, 0.19))
    chart.set_yscale("log")
    chart.set_xlim(1, steps)
    chart.set_ylim(1e-3, 2)
    chart.set_yticks([1e-3, 1e-2, 1e-1, 1], ["0.1%", "1%", "10%", "100%"])
    chart.minorticks_off()
    chart.set_xticks([1] + list(range(steps // 6, steps + 1, steps // 6)) if steps >= 6 else range(1, steps + 1))
    chart.tick_params(labelsize=14, colors=MUTED, length=0)
    chart.grid(axis="y", color="#e3e3e3")
    for s in chart.spines.values():
        s.set_visible(False)
    chart.set_xlabel("time step", fontsize=15, color=MUTED)
    fig.text(0.04, 0.28, "Share of each time step left undone, lower is better (log scale, median of the last 5 steps)",
             fontsize=16, color=INK)
    # Smoothed over the last 5 steps so that single easy steps do not hide the lines.
    smooth = [np.array([np.median(u[max(0, s - 4): s + 1]) for s in range(steps)]) for u in undone]
    lines = [chart.plot([], [], color=c, lw=2.5, label=n)[0] for _, n, _, c in solvers]
    chart.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=13)
    balls = [None] * len(solvers)
    began = movie.now()
    for s in range(1, steps + 1):
        clock.set_text(f"time step {s} of {steps}")
        for i, (ax, art) in enumerate(pictures):
            blown = failed[i] and s >= failed[i]
            if s == failed[i]:
                ax.set_axis_off()
                fig.text(0.04 + 0.315 * i + (0.125 if system == "crystal" else 0.14), 0.58 if system == "crystal" else 0.755, f"Blew up at\ntime step {s}",
                         fontsize=30, weight="bold", color=BAD, ha="center", va="center",
                         bbox=dict(facecolor="white", edgecolor=BAD, pad=14))
            if not blown:
                if system == "crystal":
                    art.set_data(schlieren(data[i]["frames"][index, s].float().numpy()))
                else:
                    f = data[i]["frames"][index, s - 1].numpy()
                    for line, strand in zip(art, f[:, :-1]):
                        line.set_data_3d(*strand.T)
                    if balls[i] is not None:
                        balls[i].remove()
                    c = f[0, -1]
                    balls[i] = ax.plot_surface(*(ball + c[:, None, None]), color="#e8c9a8", linewidth=0, zorder=1)
            value = smooth[i][s - 1]
            notes[i].set_text("Blew up: the simulation is lost" if blown else f"{percent(value)} left undone")
            notes[i].set_color(BAD if blown else INK)
            ok = np.isfinite(undone[i][:s])
            lines[i].set_data(np.arange(1, s + 1)[ok], np.maximum(smooth[i][:s][ok], 1e-3))
        first = s in failed
        if first or s == steps // 2:
            still = stills / f"{system}_{'fail' if first else 'mid'}_part{1 + (solvers is spec['parts'][1][1])}_step{s}.png"
            still.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(still, dpi=100)
        if first:
            print(f"  blow-up at time step {s}: video time {movie.now()}, still {still}", flush=True)
        movie.add(fig, spec["hold"] + (2 * FPS if first else 0) + (2 * FPS if s == steps else 0))
    plt.close(fig)
    print(f"{heading}: simulation {index + 1}, {began} to {movie.now()}; median undone over all steps "
          + ", ".join(f"{n} {percent(np.median(u))}" for (_, n, *_), u in zip(solvers, undone)), flush=True)


def render(system, out):
    spec, movie = SYSTEMS[system], Movie(out)
    intro(movie, spec)
    for heading, solvers, pick_failure in spec["parts"]:
        part(movie, system, spec, heading, solvers, pick_failure, Path("report/figs/video_stills"))
    print(f"scores table: {movie.now()}")
    closing(movie, spec)
    movie.close()
    print(f"wrote {out}")
