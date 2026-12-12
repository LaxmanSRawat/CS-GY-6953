"""A fresh labelled question set for EVALUATION ONLY, the size of the private leaderboard (70% of 600 = 420).

    python src/make_fresh.py --n 420 --seed 0        # writes fresh/fresh420_s0.csv
    python src/make_fresh.py --seed 1 --per-template 300 --count mulsub=3000 --count mul=200 \
        --exclude-fresh --out fresh/F01_s1.csv       # F01: a large set weighted towards "N * N - N"

It copies the generator the provided data appears to come from (checked on all 2,700 provided questions): the six
templates in equal numbers, two-digit numbers drawn uniformly from 10 to 99, one-digit factors from 2 to 9, and the
two two-digit numbers of a question sorted as in the data (smaller first in "N + N" and in the factors of
"N * N - N"; larger first in "N - N" and "(N - N) * N"). Every expression that is in train, validation or test is
excluded, and so are repeats; --exclude-fresh also excludes every earlier set in fresh/, so the sets are disjoint.
--count KEY=K (keys as in common.TEMPLATE_KEYS) overrides one template's count. "N * N" has only 720 possible
questions and the provided splits use 450 of them, so at most 270 fresh ones exist (200 once fresh420_s0 is excluded).

The rules forbid training on generated labelled problems. This set is never used for training or tuning: it only
estimates how the frozen final model scores on unseen questions from the same distribution (as the course staff's
"fresh hidden set" would), and its use must be disclosed in the report.
"""
import argparse
import random
from pathlib import Path

import pandas as pd

import common as C

DIFFICULTY = {"N + N": "easy", "N - N": "easy", "N * N": "medium", "N + N * N": "medium",
              "(N - N) * N": "hard", "N * N - N": "hard"}


def two_digit():
    return random.randint(10, 99)


def one_digit():
    return random.randint(2, 9)


def pair(ascending):
    a, b = sorted((two_digit(), two_digit()))
    return (a, b) if ascending else (b, a)


def draw(template):
    if template == "N + N":
        a, b = pair(True)
        return f"{a} + {b}"
    if template == "N - N":
        a, b = pair(False)
        return f"{a} - {b}"
    if template == "N * N":
        return f"{two_digit()} * {one_digit()}"
    if template == "N + N * N":
        return f"{two_digit()} + {one_digit()} * {one_digit()}"
    if template == "(N - N) * N":
        a, b = pair(False)
        return f"({a} - {b}) * {one_digit()}"
    if template == "N * N - N":
        a, b = pair(True)
        return f"{a} * {b} - {two_digit()}"
    raise ValueError(template)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=420, help="questions in total (a multiple of 6), equal per template")
    ap.add_argument("--per-template", type=int, default=None, help="questions per template (overrides --n)")
    ap.add_argument("--count", action="append", default=[], metavar="KEY=K",
                    help="questions for one template, e.g. mulsub=3000 (repeatable; keys in common.TEMPLATE_KEYS)")
    ap.add_argument("--exclude-fresh", action="store_true", help="also exclude every expression in fresh/*.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.per_template is None:
        assert args.n % 6 == 0
        args.per_template = args.n // 6
    counts = {t: args.per_template for t in DIFFICULTY}
    for kv in args.count:
        key, k = kv.split("=")
        counts[C.TEMPLATE_KEYS[key]] = int(k)
    random.seed(args.seed)

    frames = [C.load_split(s) for s in ("train", "validation", "test")]
    if args.exclude_fresh:
        frames += [pd.read_csv(f) for f in sorted((C.ROOT / "fresh").glob("*.csv"))]
    seen = set(pd.concat(frames).expression)
    rows = []
    for template in DIFFICULTY:
        k = misses = 0
        while k < counts[template]:
            e = draw(template)
            assert C.template_of(e) == template
            if e in seen:
                misses += 1
                if misses > 200_000:   # the template's unused questions have run out
                    raise SystemExit(f"only {k} unused {template!r} questions exist; lower its count")
                continue
            misses = 0
            seen.add(e)
            ans = C._value(e)
            assert ans is not None and ans >= 0, e
            rows.append({"expression": e, "difficulty": DIFFICULTY[template], "answer": ans})
            k += 1
    df = pd.DataFrame(rows).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    out = Path(args.out or C.ROOT / "fresh" / f"fresh{len(df)}_s{args.seed}.csv")
    df.insert(0, "id", [f"{out.stem}_{i:05d}" if args.out else f"fresh_s{args.seed}_{i:04d}" for i in range(len(df))])

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} questions, {df.difficulty.value_counts().to_dict()}, "
          f"answers {df.answer.min()} to {df.answer.max()}")
    print("by template:", pd.Series([C.template_of(e) for e in df.expression]).value_counts().to_dict())


if __name__ == "__main__":
    main()
