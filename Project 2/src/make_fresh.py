"""A fresh labelled question set for EVALUATION ONLY, the size of the private leaderboard (70% of 600 = 420).

    python src/make_fresh.py --n 420 --seed 0        # writes fresh/fresh420_s0.csv

It copies the generator the provided data appears to come from (checked on all 2,700 provided questions): the six
templates in equal numbers, two-digit numbers drawn uniformly from 10 to 99, one-digit factors from 2 to 9, and the
two two-digit numbers of a question sorted as in the data (smaller first in "N + N" and in the factors of
"N * N - N"; larger first in "N - N" and "(N - N) * N"). Every expression that is in train, validation or test is
excluded, and so are repeats.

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
    ap.add_argument("--n", type=int, default=420, help="questions in total (a multiple of 6)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    assert args.n % 6 == 0
    random.seed(args.seed)

    seen = set(pd.concat([C.load_split(s) for s in ("train", "validation", "test")]).expression)
    rows = []
    for template in DIFFICULTY:
        k = 0
        while k < args.n // 6:
            e = draw(template)
            assert C.template_of(e) == template
            if e in seen:
                continue
            seen.add(e)
            ans = C._value(e)
            assert ans is not None and ans >= 0, e
            rows.append({"expression": e, "difficulty": DIFFICULTY[template], "answer": ans})
            k += 1
    df = pd.DataFrame(rows).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    df.insert(0, "id", [f"fresh_s{args.seed}_{i:04d}" for i in range(len(df))])

    out = Path(args.out or C.ROOT / "fresh" / f"fresh{args.n}_s{args.seed}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} questions, {df.difficulty.value_counts().to_dict()}, "
          f"answers {df.answer.min()} to {df.answer.max()}")


if __name__ == "__main__":
    main()
