"""Shared pieces for Project 2: data, the fixed prompt template, the answer parser,
reward functions and the LoRA parameter budget.

`python src/common.py` prints the trainable-parameter count of common LoRA layouts.

The prompt and the parser are part of the submission: once a run is submitted, its
prompt name is recorded in its config and must not change. If the course's official
parser differs from `parse_answer`, replace it here and re-score with src/evaluate.py.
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
    # v7 / v7r (session 8 probes, not yet trained): v3 plus a check of a final subtraction by adding the
    # subtracted number back. Three quarters of E02's remaining errors start in that subtraction (off by 10 or
    # 100), and additions fail far less often. v7's example shows a check that passes; v7r's example also shows
    # one that fails and the redone subtraction (the deliberate slip, 4013, is in the example only).
    "v7": {
        "system": "You are a careful assistant that solves arithmetic problems.",
        "user": (
            "Compute {expression}.\n"
            "Write one operation per line, following the order of operations, and nothing else. "
            "Multiply two-digit numbers by splitting the second one into tens and units. "
            "If the last operation is a subtraction, check it on the next line by adding the subtracted number "
            "back to the result. If the check does not give the number you subtracted from, redo the subtraction. "
            "The last line must be FINAL: <integer>, with no other text on it."
        ),
        "shots": [
            ("(43 - 17) * 6", "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"),
            ("47 * 86 - 39", "47 * 80 = 3760\n47 * 6 = 282\n3760 + 282 = 4042\n4042 - 39 = 4003\n"
                             "Check: 4003 + 39 = 4042\nFINAL: 4003"),
        ],
    },
    "v7r": {
        "system": "You are a careful assistant that solves arithmetic problems.",
        "user": (
            "Compute {expression}.\n"
            "Write one operation per line, following the order of operations, and nothing else. "
            "Multiply two-digit numbers by splitting the second one into tens and units. "
            "If the last operation is a subtraction, check it on the next line by adding the subtracted number "
            "back to the result. If the check does not give the number you subtracted from, redo the subtraction. "
            "The last line must be FINAL: <integer>, with no other text on it."
        ),
        "shots": [
            ("(43 - 17) * 6", "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"),
            ("47 * 86 - 39", "47 * 80 = 3760\n47 * 6 = 282\n3760 + 282 = 4042\n4042 - 39 = 4013\n"
                             "Check: 4013 + 39 = 4052, not 4042\n4042 - 39 = 4003\n"
                             "Check: 4003 + 39 = 4042\nFINAL: 4003"),
        ],
    },
    # v8 / v8l (session 8, W00 then W81/W82): v3, but a two-digit number c is subtracted from the (at least
    # three-digit) sum S by the complement, S - c = (S - 100) + (100 - c). F01 found that 60% of E02's errors start
    # in the final "4-digit - 2-digit" subtraction, off by 10 or 100 (a borrow), while its additions fail far less
    # often. v8 writes it on one line, as planned (4042 - 39 = 3942 + 61 = 4003); v8l writes one operation per line,
    # as the prompt's own rule asks. Meant to be trained from E02's adapter (--init-adapter), not from the base model.
    "v8": {
        "system": "You are a careful assistant that solves arithmetic problems.",
        "user": (
            "Compute {expression}.\n"
            "Write one operation per line, following the order of operations, and nothing else. "
            "Multiply two-digit numbers by splitting the second one into tens and units. "
            "Subtract a two-digit number from a number with three or more digits by taking 100 off that number "
            "and adding what the two-digit number lacks to make 100. "
            "The last line must be FINAL: <integer>, with no other text on it."
        ),
        "shots": [
            ("(43 - 17) * 6", "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"),
            ("47 * 86 - 39", "47 * 80 = 3760\n47 * 6 = 282\n3760 + 282 = 4042\n4042 - 39 = 3942 + 61 = 4003\n"
                             "FINAL: 4003"),
        ],
    },
    "v8l": {
        "system": "You are a careful assistant that solves arithmetic problems.",
        "user": (
            "Compute {expression}.\n"
            "Write one operation per line, following the order of operations, and nothing else. "
            "Multiply two-digit numbers by splitting the second one into tens and units. "
            "Subtract a two-digit number from a number with three or more digits by taking 100 off that number, "
            "then adding what the two-digit number lacks to make 100. "
            "The last line must be FINAL: <integer>, with no other text on it."
        ),
        "shots": [
            ("(43 - 17) * 6", "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"),
            ("47 * 86 - 39", "47 * 80 = 3760\n47 * 6 = 282\n3760 + 282 = 4042\n4042 - 100 = 3942\n100 - 39 = 61\n"
                             "3942 + 61 = 4003\nFINAL: 4003"),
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
# The strictest reading of the rules ("the response must end with a separate line containing FINAL: followed by
# the integer"): the last non-empty line must be exactly "FINAL: <int>". Any official parser that accepts the
# rules' format accepts these answers too, so our validation numbers are a floor, not a hope. (Session 2 found
# that the starter runs write a guessed "FINAL: n" FIRST and work after it: 93% under a last-FINAL-anywhere parser,
# 56% under this one, 51% under a first-FINAL parser.)
_FINAL_LINE = re.compile(r"^[ \t]*FINAL:[ \t]*(-?\d+)[ \t]*$")


def parse_answer(text):
    """Integer on the response's last non-empty line if that line is 'FINAL: <int>', else None."""
    lines = [l for l in (text or "").splitlines() if l.strip()]
    m = _FINAL_LINE.match(lines[-1]) if lines else None
    return int(m.group(1)) if m else None


_FINAL_ANY = re.compile(r"FINAL:\s*(-?\d+)")


def parse_answer_lenient(text):
    """Diagnostic only: the last 'FINAL: <int>' anywhere, even mid-line or with trailing text.
    The gap between this and parse_answer measures how much a run loses to formatting."""
    m = _FINAL_ANY.findall(text or "")
    return int(m[-1]) if m else None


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
