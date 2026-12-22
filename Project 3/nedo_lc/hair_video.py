"""Render the hair simulations saved by `hair_eval sim --save-trajectory` as a side-by-side video.

    python -m nedo_lc.hair_video --traj results/hair/video/trajectories.pt --out results/hair/video/hair.mp4

One panel per solver (L-BFGS and tuned GD with memory carried, then every learned model), all from the same
start on the same moving head, with the same iterations per time step. The panel title gives the solver's
median share of each step left undone from sim.csv in the same folder, when it is there. Writes MP4 through
imageio-ffmpeg (pip install imageio-ffmpeg) or ffmpeg on the PATH, otherwise a GIF.
"""
import argparse
import csv
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib import animation  # noqa: E402

from .hair import RADIUS  # noqa: E402

ORDER = ("L-BFGS", "tuned GD", "learned", "safeguard")


def split_key(key):
    """setting/budget/solver/run/memory, where run itself may contain '/' (e.g. hair/scratch_s0)."""
    setting, budget, solver, rest = key.split("/", 3)
    run, memory = rest.rsplit("/", 1)
    return setting, budget, solver, run, memory


def panels(traj, setting=None, budget=None):
    """(title, frames) per solver: memory carried only, sorted classical first."""
    chosen = []
    for key, frames in traj["frames"].items():
        s, b, solver, run, memory = split_key(key)
        if memory != "carried" or (setting and s != setting) or (budget and int(b) != budget):
            continue
        name = solver if run == "-" else run.split("/")[-1]
        chosen.append(((ORDER.index(solver) if solver in ORDER else 9, name), key, name, frames))
    chosen.sort()
    return [(key, name, frames) for _, key, name, frames in chosen]


def scores(folder):
    """Median share undone per (setting, budget, solver, run) from sim.csv, if present."""
    path = Path(folder) / "sim.csv"
    if not path.exists():
        return {}
    return {(r["setting"], r["budget"], r["solver"], r["run"], r["memory"]): float(r["undone"])
            for r in csv.DictReader(open(path))}


def render(traj_path, out, sample=0, every=1, fps=30, setting=None, budget=None):
    traj = torch.load(traj_path, map_location="cpu", weights_only=False)
    chosen = panels(traj, setting, budget)
    if not chosen:
        raise SystemExit("no trajectories to draw (check --setting and --budget)")
    undone = scores(Path(traj_path).parent)
    frames = [f[sample, ::every].numpy() for _, _, f in chosen]     # (T, S, M + 1, 3): last column = head centre
    T = min(len(f) for f in frames)
    hair = [f[:, :, :-1] for f in frames]
    head = [f[:, 0, -1] for f in frames]
    every_point = torch.from_numpy(hair[0]).reshape(-1, 3)
    lo, hi = every_point.amin(0).numpy() - 2, every_point.amax(0).numpy() + 2
    half = (hi - lo).max() / 2
    mid = (hi + lo) / 2

    cols = min(len(chosen), 3)
    rows = -(-len(chosen) // cols)
    fig = plt.figure(figsize=(4.2 * cols, 4.4 * rows), dpi=100)
    u, v = torch.meshgrid(torch.linspace(0, 2 * torch.pi, 24), torch.linspace(0, torch.pi, 12), indexing="ij")
    ball = RADIUS * torch.stack((u.cos() * v.sin(), u.sin() * v.sin(), v.cos())).numpy()
    axes, lines, balls = [], [], []
    for i, (key, name, _) in enumerate(chosen):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        s, b, solver, run, memory = split_key(key)
        score = undone.get((s, b, solver, run, memory))
        ax.set_title(name + (f"\n{score:.2%} of each step left undone" if score is not None else ""), fontsize=10)
        ax.set_xlim(mid[0] - half, mid[0] + half)
        ax.set_ylim(mid[1] - half, mid[1] + half)
        ax.set_zlim(mid[2] - half, mid[2] + half)
        ax.set_box_aspect((1, 1, 1), zoom=1.9)
        ax.view_init(elev=8, azim=-60)
        ax.set_axis_off()
        lines.append([ax.plot([], [], [], color="#5b3a1e", lw=0.9)[0] for _ in range(hair[i].shape[1])])
        balls.append(None)
        axes.append(ax)
    fig.suptitle(f"hair, {chosen[0][0].split('/')[0]}, {chosen[0][0].split('/')[1]} iterations per time step", fontsize=12)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0, hspace=0.08)

    def draw(t):
        for i, ax in enumerate(axes):
            x = hair[i][t]
            if not (abs(x) < 1e3).all():                 # this solver blew up: freeze and say so
                ax.set_title(chosen[i][1] + "\nblew up", fontsize=10, color="red")
                continue
            for s, line in enumerate(lines[i]):
                line.set_data_3d(x[s, :, 0], x[s, :, 1], x[s, :, 2])
            if balls[i] is not None:
                balls[i].remove()
            c = head[i][t]
            balls[i] = ax.plot_surface(ball[0] + c[0], ball[1] + c[1], ball[2] + c[2], color="#e8c9a8", alpha=0.9,
                                       linewidth=0, shade=True)
        return []

    anim = animation.FuncAnimation(fig, draw, frames=T, interval=1000 / fps)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio_ffmpeg
        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        have_ffmpeg = True
    except ImportError:
        have_ffmpeg = shutil.which("ffmpeg") is not None
    if out.suffix == ".mp4" and not have_ffmpeg:
        out = out.with_suffix(".gif")
        print("no ffmpeg: writing a GIF instead (pip install imageio-ffmpeg for MP4)")
    writer = animation.FFMpegWriter(fps=fps, bitrate=3000) if out.suffix == ".mp4" else animation.PillowWriter(fps=fps)
    anim.save(out, writer=writer)
    plt.close(fig)
    print(f"wrote {out} ({T} frames, {len(chosen)} panels)")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sample", type=int, default=0, help="which simulation of the batch to draw")
    p.add_argument("--every", type=int, default=1, help="draw every k-th time step")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--setting")
    p.add_argument("--budget", type=int)
    a = p.parse_args()
    render(a.traj, a.out, a.sample, a.every, a.fps, a.setting, a.budget)


if __name__ == "__main__":
    main()
