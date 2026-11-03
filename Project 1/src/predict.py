"""Write a checked submission.csv from one or more finished runs (their saved flip-TTA test logits).

  python src/predict.py runs/F01_r18w42_full --tag S01_r18w42
  python src/predict.py runs/A runs/B --tag S02_ens       # averages softmax; the summed params must stay under 5M

Writes submissions/<tag>/submission.csv plus meta.json (runs, params, held-out accuracy when every run has val
logits on the shared split) and refuses to write if the format or the parameter total is wrong.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PARAM_LIMIT = 5_000_000


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--tag", required=True)
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--tta", default="flip", choices=["flip", "shift"],
                   help="shift reads the *_logits_shift.npy files written by src/tta.py")
    args = p.parse_args()
    sfx = "_shift" if args.tta == "shift" else ""

    runs = [Path(r) for r in args.runs]
    cfgs = [json.load(open(r / "config.json")) for r in runs]
    params = sum(c["params"] for c in cfgs)
    if params > PARAM_LIMIT:
        raise SystemExit(f"total parameters {params:,} exceed {PARAM_LIMIT:,}")

    probs = np.mean([softmax(np.load(r / f"test_logits{sfx}.npy")) for r in runs], 0)
    pack = np.load(Path(args.data) / "cifar_pack.npz")
    sample = pd.read_csv(Path(args.data) / "sample_submission.csv")
    sub = pd.DataFrame({"id": pack["test_id"], "label": probs.argmax(1).astype(int)})
    sub = sample[["id"]].merge(sub, on="id", how="left")
    assert len(sub) == len(sample) and sub.label.notna().all() and sub.label.between(0, 9).all()
    assert list(sub.columns) == ["id", "label"] and (sub.id.values == sample.id.values).all()

    meta = {"tag": args.tag, "runs": [str(r) for r in runs], "params": params, "tta": args.tta,
            "pred_class_counts": np.bincount(sub.label, minlength=10).tolist()}
    if all((r / f"val_logits{sfx}.npy").exists() for r in runs):
        from train import val_split
        y = pack["y_train"]
        _, va = val_split(y, cfgs[0]["n_val"])
        vp = np.mean([softmax(np.load(r / f"val_logits{sfx}.npy")) for r in runs], 0)
        meta["val_acc_tta"] = float((vp.argmax(1) == y[va]).mean())

    out = ROOT / "submissions" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out / "submission.csv", index=False)
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(json.dumps(meta))
    print(f"kaggle competitions submit cifar-10-res-net-architecture-challenge-dl -f '{out / 'submission.csv'}' -m '{args.tag}'")


if __name__ == "__main__":
    main()
