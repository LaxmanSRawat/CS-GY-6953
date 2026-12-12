"""Judge finished runs question by question, from their saved completions (seconds, no GPU).

    python src/compare.py runs/B01_starter runs/P01_starter_v2 ... [--ref runs/B01_starter] [--errors 5]

For every run: validation accuracy overall, per difficulty and per template; fixes and breaks against the
reference (questions it gets right that the reference got wrong, and the reverse; a difference only counts when
it clearly exceeds the square root of fixes + breaks); agreement of its test predictions with the reference's;
and for training runs, the reward curve and the share of groups whose completions all scored the same (they give
GRPO no signal). --errors N prints N wrong validation completions per run.
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

import common as C


def load(run, split):
    """Saved completions, re-parsed with the current common.parse_answer (so older runs are scored alike)."""
    f = Path(run) / f"{split}_completions.jsonl"
    if not f.exists():
        return None
    d = pd.read_json(f, lines=True)
    d["pred"] = pd.array([C.parse_answer(c) for c in d.completion], dtype="Int64")
    return d


def training_stats(run):
    f = Path(run) / "log.jsonl"
    if not f.exists():
        return ""
    logs = [json.loads(l) for l in open(f)]
    steps = [l for l in logs if "reward" in l]
    if not steps:
        return ""
    k = max(1, len(steps) // 10)
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    r0, r1 = mean([s["reward"] for s in steps[:k]]), mean([s["reward"] for s in steps[-k:]])
    z0 = mean([s.get("frac_reward_zero_std", 0) for s in steps[:k]])
    z1 = mean([s.get("frac_reward_zero_std", 0) for s in steps[-k:]])
    ln = mean([s.get("completions/mean_length", 0) for s in steps[-k:]])
    clip = mean([s.get("completions/clipped_ratio", 0) for s in steps[-k:]])
    return (f"reward {r0:.3f} -> {r1:.3f} (first/last 10%), groups with no signal {z0:.0%} -> {z1:.0%}, "
            f"final completion length {ln:.0f} tokens, clipped {clip:.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ref", default=None, help="reference run (default: the first)")
    ap.add_argument("--errors", type=int, default=0)
    ap.add_argument("--split", default="validation",
                    help="train: the training questions (biased; only to rank runs that tie on validation); "
                         "holdout: the training questions a --holdout run kept out of training; any other name: "
                         "a fresh set scored with evaluate.py --questions, e.g. F01_s1 for runs/_fresh/<run>")
    args = ap.parse_args()
    ref = args.ref or args.runs[0]
    rv, rt = load(ref, args.split), load(ref, "test")

    rows = {}
    for run in args.runs:
        v = load(run, args.split)
        if v is None:
            print(f"{run}: no {args.split} completions")
            continue
        v["ok"] = (v.pred == v.answer).fillna(False).astype(bool)
        name = Path(run).name
        row = {"acc": v.ok.mean() * 100}
        for d in C.DIFFICULTIES:
            row[d[0].upper()] = v[v.difficulty == d].ok.mean() * 100
        for t, g in v.groupby("template"):
            row[t] = g.ok.mean() * 100
        # Collapse check: share of "N * N - N" answers whose first line multiplies by a multiple of ten (the split
        # taught by prompt v3). Healthy v3 runs split 98%; collapsed runs (T01, H02) about 6%.
        mm = v[v.expression.map(C.template_of) == "N * N - N"]
        if len(mm):
            row["split%"] = mm.completion.str.split("\n").str[0].str.match(r"^\s*\d+\s*\*\s*\d0\s*=").mean() * 100
        if rv is not None and Path(run) != Path(ref):
            m = v.merge(rv[["id", "pred"]], on="id", suffixes=("", "_ref"))
            ref_ok = (m.pred_ref == m.answer).fillna(False).astype(bool)
            row["fix"] = int((m.ok & ~ref_ok).sum())
            row["break"] = int((~m.ok & ref_ok).sum())
        t = load(run, "test")
        if t is not None and rt is not None and Path(run) != Path(ref):
            m = t.merge(rt[["id", "pred"]], on="id", suffixes=("", "_ref"))
            row["test_agree"] = (m.pred == m.pred_ref).fillna(False).mean() * 100
        rows[name] = row
        stats = training_stats(run)
        if stats:
            print(f"{name}: {stats}")
        if args.errors:
            for r in v[~v.ok].head(args.errors).itertuples():
                print(f"    {r.expression} = {r.answer}, got {r.pred}: {r.completion!r}")
    df = pd.DataFrame(rows).T
    order = ["acc", "E", "M", "H"] + sorted(c for c in df.columns if "N" in c) + \
        [c for c in ("split%", "fix", "break", "test_agree") if c in df.columns]
    print(f"\n{args.split} split; reference for fix/break/test_agree: {Path(ref).name}")
    print(df[order].round(1).to_string())
    # Questions per column and the standard error at the reference's accuracy, so a gap can be read against noise
    # (large fresh sets such as F01 exist to make the "N * N - N" column precise).
    if rv is not None:
        rv["ok"] = (rv.pred == rv.answer).fillna(False).astype(bool)
        rv["template"] = rv.expression.map(C.template_of)
        groups = {"acc": rv, **{d[0].upper(): rv[rv.difficulty == d] for d in C.DIFFICULTIES},
                  **dict(tuple(rv.groupby("template")))}
        se = {c: f"{len(g)}/{100 * math.sqrt(max(g.ok.mean() * (1 - g.ok.mean()), 1 / len(g)) / len(g)):.1f}"
              for c, g in groups.items() if c in order}
        print("questions / standard error (points, at the reference's accuracy): "
              + ", ".join(f"{c} {se[c]}" for c in order if c in se))


if __name__ == "__main__":
    main()
