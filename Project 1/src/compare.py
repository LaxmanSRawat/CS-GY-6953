"""Judge finished runs against a reference run, from saved logits only (no GPU, a few seconds).

  python src/compare.py runs/E07e_wrn28w58_fm3_1200ep                      # against E07d and the three teachers
  python src/compare.py runs/A runs/B --ref runs/E03a_wrn28w58_strong
  python src/compare.py runs/T01_wrn28_10_strong runs/T02_wrn28_10_sam05 --ensemble   # held-out of the softmax average

For each run it prints held-out accuracy (flip TTA, and shift TTA when tta.py has been run), the images it fixes and
breaks against the reference, cat/dog errors, agreement with the teacher ensemble on the test images, the number of
test images where it disagrees with the reference, and the held-out curve every 100 epochs. A difference is only
meaningful when fixes - breaks is well beyond 2 * sqrt(fixes + breaks).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from train import ROOT, val_split

CAT, DOG = 3, 5
TEACHERS = ["runs/T01_wrn28_10_strong", "runs/T02_wrn28_10_sam05", "runs/T03_wrn28_10_sam05_ls0"]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def load(r, split, tta="flip"):
    f = Path(r) / f"{split}_logits{'_shift' if tta == 'shift' else ''}.npy"
    return np.load(f) if f.exists() else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--ref", default="runs/E07d_wrn28w58_fm3_600ep")
    p.add_argument("--teachers", nargs="*", default=TEACHERS)
    p.add_argument("--data", default=str(ROOT / "data" / "cifar_pack.npz"))
    p.add_argument("--ensemble", action="store_true", help="only print the held-out accuracy of the runs averaged")
    args = p.parse_args()
    y = np.load(args.data)["y_train"]
    _, va = val_split(y, 5000)
    yv = y[va]
    if args.ensemble:
        print(f"{(np.mean([softmax(load(r, 'val')) for r in args.runs], 0).argmax(1) == yv).mean():.4f}")
        return
    ref_v, ref_t = load(args.ref, "val").argmax(1), load(args.ref, "test").argmax(1)
    teach_t = np.mean([softmax(load(t, "test")) for t in args.teachers], 0).argmax(1)
    print(f"reference {Path(args.ref).name}: held-out {(ref_v == yv).mean():.4f}, "
          f"test agreement with {len(args.teachers)} teachers {(ref_t == teach_t).mean():.3f}")
    for r in map(Path, args.runs):
        pv, pt = load(r, "val").argmax(1), load(r, "test").argmax(1)
        ok, ref_ok = pv == yv, ref_v == yv
        fixes, breaks = int((ok & ~ref_ok).sum()), int((~ok & ref_ok).sum())
        catdog = int((~ok & np.isin(yv, [CAT, DOG])).sum())
        line = (f"{r.name}: held-out {ok.mean():.4f} ({ok.mean() - ref_ok.mean():+.4f}), fixes {fixes}, breaks {breaks} "
                f"(noise about +-{2 * np.sqrt(fixes + breaks):.0f}), cat/dog errors {catdog}, "
                f"test agreement {(pt == teach_t).mean():.3f}, test disagreements with ref {int((pt != ref_t).sum())}")
        sv = load(r, "val", "shift")
        if sv is not None:
            line += f", shift TTA {(sv.argmax(1) == yv).mean():.4f}"
        print(line)
        recs = [json.loads(l) for l in open(r / "log.jsonl")]
        curve = [f"{x['epoch']}: {x.get('val_ema', x.get('val')):.4f}" for x in recs
                 if "val" in x and (x["epoch"] % 100 == 0 or x is recs[-1])]
        print("  curve (EMA)", ", ".join(curve))


if __name__ == "__main__":
    main()
