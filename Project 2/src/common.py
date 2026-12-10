"""Shared pieces for Project 2: data, the fixed prompt template, the answer parser,
reward functions and the LoRA parameter budget.

`python src/common.py` prints the trainable-parameter count of common LoRA layouts.

The prompt and the parser are part of the submission: once a run is submitted, its
prompt name is recorded in its config and must not change. `parse_answer` is the official
parser from starter/reward.py.
"""
import re
from pathlib import Path

import pandas as pd

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PARAM_LIMIT = 1_000_000
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DIFFICULTIES = ("easy", "medium", "hard")

# Shapes of Qwen2.5-0.5B: hidden 896, MLP 4864, 14 query heads and 2 KV heads of size 64, 24 layers.
N_LAYERS = 24
MODULE_SHAPES = {  # (in_features, out_features)
    "q_proj": (896, 896),
    "k_proj": (896, 128),
    "v_proj": (896, 128),
    "o_proj": (896, 896),
    "gate_proj": (896, 4864),
    "up_proj": (896, 4864),
    "down_proj": (4864, 896),
}


def load_split(split):
    """train / validation / test as a DataFrame with id, expression, difficulty (and answer)."""
    return pd.read_csv(DATA / f"{split}.csv")


def template_of(expression):
    """The question's template, e.g. 'N * N - N', for per-template error analysis."""
    return re.sub(r"\d+", "N", expression)


# Short names for the six templates, usable on a command line (train_grpo.py --oversample mulsub=3).
TEMPLATE_KEYS = {"add": "N + N", "sub": "N - N", "mul": "N * N", "addmul": "N + N * N",
                 "parenmul": "(N - N) * N", "mulsub": "N * N - N"}


# ---------------------------------------------------------------- prompts
# A prompt is a list of chat messages built only from the expression (never the id or difficulty).
PROMPTS = {
    # The supplied baseline's prompt, copied from starter/reward.py (no system message, as there).
    "starter": {
        "user": ("Calculate {expression}. Use standard order of operations. Show brief working if helpful. "
                 "End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42"),
    },
    "v1": {
        "system": "You are a careful assistant that solves arithmetic problems.",
        "user": (
            "Compute {expression}.\n"
            "Work it out step by step, one operation per line, following the order of operations. "
            "End your response with a separate line of the form FINAL: <integer>."
        ),
    },
    # P01: v1 with one worked example as an earlier chat turn (the example on the competition page, not a
    # training question). Putting the example inside the user message instead made the base model copy
    # "FINAL: 156" verbatim (5% on 60 validation questions, 2026-12-03).
    "v2": {
        "system": "You are a careful assistant that solves arithmetic problems.",
        "user": (
            "Compute {expression}.\n"
            "Write one operation per line, following the order of operations, and nothing else. "
            "The last line must be FINAL: <integer>, with no other text on it."
        ),
        "shots": [("(43 - 17) * 6", "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156")],
    },
    # P02: v2 plus a second worked example that splits a two-digit by two-digit product into two two-digit by
    # one-digit products, which the model gets right (P01: 100% on N * N, 62% on N * N - N). The example is
    # made up and appears in no split.
    "v3": {
        "system": "You are a careful assistant that solves arithmetic problems.",
        "user": (
            "Compute {expression}.\n"
            "Write one operation per line, following the order of operations, and nothing else. "
            "Multiply two-digit numbers by splitting the second one into tens and units. "
            "The last line must be FINAL: <integer>, with no other text on it."
        ),
        "shots": [
            ("(43 - 17) * 6", "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"),
            ("47 * 86 - 39", "47 * 80 = 3760\n47 * 6 = 282\n3760 + 282 = 4042\n4042 - 39 = 4003\nFINAL: 4003"),
        ],
    },
    # P03: v3 plus subtraction of a two-digit number in two steps (tens, then units). Two of P02's three
    # remaining validation errors are borrows in "4-digit - 2-digit" (7566 - 68, 3072 - 67).
    "v4": {
        "system": "You are a careful assistant that solves arithmetic problems.",
        "user": (
            "Compute {expression}.\n"
            "Write one operation per line, following the order of operations, and nothing else. "
            "Multiply two-digit numbers by splitting the second one into tens and units. "
            "Subtract a two-digit number by subtracting its tens first, then its units. "
            "The last line must be FINAL: <integer>, with no other text on it."
        ),
        "shots": [
            ("(43 - 17) * 6", "43 - 10 = 33\n33 - 7 = 26\n26 * 6 = 156\nFINAL: 156"),
            ("47 * 86 - 39", "47 * 80 = 3760\n47 * 6 = 282\n3760 + 282 = 4042\n"
                             "4042 - 30 = 4012\n4012 - 9 = 4003\nFINAL: 4003"),
        ],
    },
    # V601-V603: v3, but the number subtracted after a split product comes off the tens product (a round number,
    # never below 100, so never negative) before the units product is added. Session 5 found that the remaining
    # errors start mostly in the final "4-digit - 2-digit" subtraction, and a probe of E02 got 283/300 of the
    # round-number subtractions right against 271/300 of the ones v3 asks for. The products still come first, so
    # compare.py's split% check reads the first line as before.
    "v6": {
        "system": "You are a careful assistant that solves arithmetic problems.",
        "user": (
            "Compute {expression}.\n"
            "Write one operation per line, following the order of operations, and nothing else. "
            "Multiply two-digit numbers by splitting the second one into tens and units. "
            "If a number is subtracted from such a product, subtract it from the tens part first, "
            "then add the units part. "
            "The last line must be FINAL: <integer>, with no other text on it."
        ),
        "shots": [
            ("(43 - 17) * 6", "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"),
            ("47 * 86 - 39", "47 * 80 = 3760\n47 * 6 = 282\n3760 - 39 = 3721\n3721 + 282 = 4003\nFINAL: 4003"),
        ],
    },
    # v3 on the base model (Mac, 2026-12-03): 68.3, below v2's 80.3. It split additions too and often dropped
    # the units product. v3b limits the split to products of two two-digit numbers and spells out both parts.
    "v3b": {
        "system": "You are a careful assistant that solves arithmetic problems.",
        "user": (
            "Compute {expression}.\n"
            "Write one operation per line, following the order of operations, and nothing else. "
            "Only when both factors of a multiplication have two digits, multiply by the tens and by the units "
            "of the second factor on separate lines, then add the two results. "
            "The last line must be FINAL: <integer>, with no other text on it."
        ),
        "shots": [
            ("(43 - 17) * 6", "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"),
            ("47 * 86 - 39", "47 * 80 = 3760\n47 * 6 = 282\n3760 + 282 = 4042\n4042 - 39 = 4003\nFINAL: 4003"),
            ("58 + 7 * 4", "7 * 4 = 28\n58 + 28 = 86\nFINAL: 86"),
        ],
    },
    # S01 (SFT warm start): v3, but a subtraction from a number of 100 or more keeps one hundred with the last two
    # digits, subtracts there and adds the rest back. The second worked example is a training question (train_0142)
    # with its provided answer.
    "v7": {
        "system": "You are a careful assistant that solves arithmetic problems.",
        "user": (
            "Compute {expression}.\n"
            "Write one operation per line, following the order of operations, and nothing else. "
            "Multiply two-digit numbers by splitting the second one into tens and units. "
            "To subtract from a number of 100 or more, split it into hundreds and a rest between 100 and 199, "
            "subtract from the rest, then add the hundreds back. "
            "The last line must be FINAL: <integer>, with no other text on it."
        ),
        "shots": [
            ("(43 - 17) * 6", "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"),
            ("59 * 63 - 54", "59 * 60 = 3540\n59 * 3 = 177\n3540 + 177 = 3717\n3717 = 3600 + 117\n"
                             "117 - 54 = 63\n3600 + 63 = 3663\nFINAL: 3663"),
        ],
    },
}
DEFAULT_PROMPT = "v1"


def build_messages(expression, prompt=DEFAULT_PROMPT):
    p = PROMPTS[prompt]
    msgs = []
    if p.get("system"):
        msgs.append({"role": "system", "content": p["system"]})
    for ex, answer in p.get("shots", []):   # worked examples as earlier chat turns
        msgs.append({"role": "user", "content": p["user"].format(expression=ex)})
        msgs.append({"role": "assistant", "content": answer})
    msgs.append({"role": "user", "content": p["user"].format(expression=expression)})
    return msgs


# ---------------------------------------------------------------- parser
# The official parser, from starter/reward.py: exactly one line may start with "FINAL:", and the last non-empty line
# must be "FINAL: <integer of at most 6 digits>". Do not change it. It is stricter than the parser used for the runs
# of sessions 2 to 7 in one way: a response with two FINAL lines is now invalid.
_FINAL_MARKER = re.compile(r"(?im)^\s*FINAL\s*:")
_FINAL_LINE = re.compile(r"FINAL:\s*([+-]?[0-9]{1,6})", re.I)


def parse_answer(text):
    """The integer the official parser extracts, or None where it returns its invalid sentinel."""
    text = text or ""
    if len(_FINAL_MARKER.findall(text)) != 1:
        return None
    m = _FINAL_LINE.fullmatch(text.strip().splitlines()[-1].strip())
    return int(m.group(1)) if m else None


_FINAL_ANY = re.compile(r"FINAL:\s*(-?\d+)")


def parse_answer_lenient(text):
    """Diagnostic only: the last 'FINAL: <int>' anywhere, even mid-line or with trailing text.
    The gap between this and parse_answer measures how much a run loses to formatting."""
    m = _FINAL_ANY.findall(text or "")
    return int(m[-1]) if m else None


# ---------------------------------------------------------------- format of the last subtraction
# For "N * N - N" questions. Text matching only: no arithmetic is done here.

def direct_subtraction(completion, subtrahend):
    """(x, y) when the answer ends "x - subtrahend = y" and "FINAL: y" (prompt v3), else None."""
    lines = [line.strip() for line in (completion or "").strip().splitlines()]
    if len(lines) < 2:
        return None
    m = re.fullmatch(rf"(\d+) - {subtrahend} = (\d+)", lines[-2])
    if not m or lines[-1] != f"FINAL: {m[2]}":
        return None
    return int(m[1]), int(m[2])


def hundreds_split(completion, subtrahend):
    """(x, y) when the answer ends "x = h + r", "r - subtrahend = d", "h + d = y", "FINAL: y" (prompt v7),
    else None."""
    lines = [line.strip() for line in (completion or "").strip().splitlines()]
    if len(lines) < 4:
        return None
    split = re.fullmatch(r"(\d+) = (\d+) \+ (\d+)", lines[-4])
    if not split:
        return None
    x, hundreds, rest = split.groups()
    diff = re.fullmatch(rf"{rest} - {subtrahend} = (\d+)", lines[-3])
    if not diff:
        return None
    total = re.fullmatch(rf"{hundreds} \+ {diff[1]} = (\d+)", lines[-2])
    if not total or lines[-1] != f"FINAL: {total[1]}":
        return None
    return int(x), int(total[1])


def completion_text(completion):
    """TRL passes conversational completions as [{'role': 'assistant', 'content': ...}]."""
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion


# ---------------------------------------------------------------- rewards
# Each reward has TRL's signature: f(completions, answer, **kwargs) -> list[float].

def reward_starter(completions, answer, **kwargs):
    """The supplied baseline: 1.0 correct, 0.1 well-formatted but wrong, 0.0 otherwise."""
    out = []
    for c, a in zip(completions, answer):
        pred = parse_answer(completion_text(c))
        out.append(1.0 if pred == int(a) else 0.1 if pred is not None else 0.0)
    return out


_SAFE_EXPR = re.compile(r"^[\d\s+\-*()]+$")


def _value(expr):
    """Value of a plain integer expression (digits, + - * and parentheses only), else None.
    Used only inside the TRAINING reward to check the model's own working; never at inference."""
    expr = expr.strip()
    if not expr or not _SAFE_EXPR.match(expr):
        return None
    try:
        return eval(expr, {"__builtins__": {}}, {})  # noqa: S307 - input restricted to digits and + - * ( )
    except Exception:
        return None


def step_accuracy(text):
    """(correct, total) over the working lines of a completion. A line is checked when it has the form
    'a = b [= c ...]' with plain integer expressions; it is correct when every part has the same value.
    The FINAL line is not a step."""
    good = total = 0
    for line in (text or "").splitlines():
        if "=" not in line or line.strip().startswith("FINAL"):
            continue
        values = [_value(part) for part in line.split("=")]
        if any(v is None for v in values):
            continue
        total += 1
        good += len(set(values)) == 1
    return good, total


def reward_steps(completions, answer, **kwargs):
    """R01: the starter reward plus partial credit for correct working, so that a group whose answers are all
    wrong (or all right) can still be told apart. Correct answer: 1.0 if every checked line is right, else 0.8.
    Wrong answer in the right format: 0.1 + 0.4 * share of correct lines. No FINAL line: 0.0."""
    out = []
    for c, a in zip(completions, answer):
        text = completion_text(c)
        pred = parse_answer(text)
        good, total = step_accuracy(text)
        share = good / total if total else 0.0
        if pred is None:
            out.append(0.0)
        elif pred == int(a):
            out.append(1.0 if good == total else 0.8)
        else:
            out.append(0.1 + 0.4 * share)
    return out


REWARDS = {"starter": [reward_starter], "steps": [reward_steps]}


# ---------------------------------------------------------------- LoRA budget

def lora_param_count(rank, targets, n_layers=N_LAYERS):
    """Trainable parameters of a LoRA adapter: rank * (in + out) per adapted matrix."""
    return n_layers * sum(rank * sum(MODULE_SHAPES[t]) for t in targets)


if __name__ == "__main__":
    attn = ["q_proj", "k_proj", "v_proj", "o_proj"]
    layouts = [
        (8, ["q_proj", "v_proj"]),          # the starter
        (14, ["q_proj", "v_proj"]),
        (4, attn),
        (7, attn),
        (1, list(MODULE_SHAPES)),           # every linear layer
        (2, ["gate_proj", "up_proj", "down_proj"]),
        (16, ["q_proj", "v_proj"]),         # over
    ]
    print(f"{'rank':>4}  {'params':>9}  ok   targets")
    for r, t in layouts:
        n = lora_param_count(r, t)
        print(f"{r:>4}  {n:>9,}  {'yes' if n <= PARAM_LIMIT else 'NO '}  {','.join(t)}")
