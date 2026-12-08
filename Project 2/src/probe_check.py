"""Session 8 probes for a self-check of the final subtraction (prompts v7 / v7r). Inference only, no training.

probe 1 (forced check): for a trained run's own completions on labelled sets (validation, training set, fresh-420),
    feed the working up to and including the final subtraction, append "Check: <result> + <subtracted> =", and let
    the run's adapter continue greedily. Measures whether the check line gives the true sum (catches the slip) or
    copies the number subtracted from (rubber stamp), and whether the model then fixes the answer. Controls are
    correct completions, where a check that "fails" would break a right answer.
probe 2 (starting reward): the frozen base model with v3 against v7 / v7r on a fixed sample of training questions,
    sampled as GRPO samples (temperature 1, 64 tokens), scored with the starter reward. A lower start than v3 is
    what made v6 collapse under GRPO.

    python src/probe_check.py forced --run E02_v3_2ep --prompt v7 --out runs/_probe
    python src/probe_check.py start --prompts v3 v7 v7r --n-per-template 50 --samples 2 --out runs/_probe
"""
import argparse
import json
import os
import random
import re
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch

import common as C
from evaluate import load_model, pick_device

ROOT = C.ROOT
SUB_LINE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*=\s*(-?[\d,]+)\s*$")


def completions(path):
    return [json.loads(l) for l in open(path)]


def final_sub_slip(c):
    """For an N * N - N completion: (prefix through the final subtraction line, minuend, subtrahend, written result,
    whether that subtraction is the first wrong line). None if the working is not the usual four lines."""
    lines = c.split("\n")
    if len(lines) < 4:
        return None
    m = SUB_LINE.match(lines[3])
    if not m:
        return None
    earlier_ok = all(C.step_accuracy(l)[0] == C.step_accuracy(l)[1] for l in lines[:3])
    a, b, r = int(m.group(1)), int(m.group(2)), int(m.group(3).replace(",", ""))
    return "\n".join(lines[:4]), a, b, r, earlier_ok and a - b != r


@torch.no_grad()
def continue_greedy(tok, model, items, prompt, device, max_new_tokens=64, batch=32):
    """items: (expression, assistant prefix). Returns the greedy continuation of each prefix."""
    texts = [tok.apply_chat_template(C.build_messages(e, prompt), tokenize=False, add_generation_prompt=True) + p
             for e, p in items]
    outs = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, temperature=None,
                             top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=tok.pad_token_id,
                             eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")])
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def forced(args):
    device = pick_device(args.device)
    run = ROOT / "runs" / args.run
    sources = [run / "validation_completions.jsonl", run / "train_completions.jsonl",
               ROOT / "runs" / "_fresh" / args.run / "fresh420_s0_completions.jsonl"]
    slips, controls = [], []
    for src in sources:
        if not src.exists():
            continue
        for r in completions(src):
            if r["template"] != "N * N - N":
                continue
            s = final_sub_slip(r["completion"])
            if s is None:
                continue
            row = dict(set=src.parent.name if "_fresh" in str(src) else src.stem.split("_")[0], **r)
            if r["pred"] != r["answer"] and s[4]:
                slips.append((row, s))
            elif r["pred"] == r["answer"]:
                controls.append((row, s))
    random.Random(0).shuffle(controls)
    controls = controls[:args.n_controls]
    tok, model = load_model(str(run / "adapter"), device)
    items = [(row["expression"], f"{pre}\nCheck: {r} + {b} =") for row, (pre, a, b, r, _) in slips + controls]
    conts = continue_greedy(tok, model, items, args.prompt, device)

    out = Path(args.out) / f"forced_{args.run}_{args.prompt}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = {"slip": dict(n=0, honest=0, copied=0, other=0, fixed=0), "control": dict(n=0, honest=0, broke=0)}
    with open(out, "w") as f:
        for k, ((row, (pre, a, b, r, _)), cont) in enumerate(zip(slips + controls, conts)):
            kind = "slip" if k < len(slips) else "control"
            m = re.match(r"\s*(-?[\d,]+)", cont)
            check = int(m.group(1).replace(",", "")) if m else None
            full = f"{pre}\nCheck: {r} + {b} ={cont}"
            pred = C.parse_answer(full)
            st = stats[kind]
            st["n"] += 1
            if kind == "slip":
                st["honest" if check == r + b else "copied" if check == a else "other"] += 1
                st["fixed"] += pred == row["answer"]
            else:
                st["honest"] += check == r + b
                st["broke"] += pred != row["answer"]
            f.write(json.dumps(dict(kind=kind, set=row["set"], expression=row["expression"], answer=row["answer"],
                                    minuend=a, subtrahend=b, written=r, true_sum=r + b, check=check, pred=pred,
                                    continuation=cont)) + "\n")
    print(json.dumps({"run": args.run, "prompt": args.prompt, **stats}))
    for line in open(out):
        d = json.loads(line)
        if d["kind"] == "slip":
            print(f"  {d['expression']} = {d['answer']}: wrote {d['minuend']} - {d['subtrahend']} = {d['written']}"
                  f" | check gives {d['check']} (true {d['true_sum']}) | final {d['pred']} | "
                  + d["continuation"].replace("\n", " ; ")[:90])


@torch.no_grad()
def start(args):
    device = pick_device(args.device)
    df = C.load_split("train")
    df["template"] = df.expression.map(C.template_of)
    df = df.groupby("template").sample(args.n_per_template, random_state=0)
    tok, model = load_model(None, device)
    results = {}
    for prompt in args.prompts:
        torch.manual_seed(0)
        texts = [tok.apply_chat_template(C.build_messages(e, prompt), tokenize=False, add_generation_prompt=True)
                 for e in df.expression for _ in range(args.samples)]
        comps = []
        for i in range(0, len(texts), args.batch):
            enc = tok(texts[i:i + args.batch], return_tensors="pt", padding=True).to(device)
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=1.0,
                                 top_p=1.0, top_k=0, repetition_penalty=1.0, pad_token_id=tok.pad_token_id,
                                 eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")])
            comps += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        answers = [a for a in df.answer for _ in range(args.samples)]
        tmpls = [t for t in df.template for _ in range(args.samples)]
        rew = C.reward_starter(comps, answers)
        by_t = {t: round(sum(x for x, tt in zip(rew, tmpls) if tt == t) / tmpls.count(t), 3) for t in sorted(set(tmpls))}
        nn = [c for c, t in zip(comps, tmpls) if t == "N * N - N"]
        nn_r = [x for x, t in zip(rew, tmpls) if t == "N * N - N"]
        split = sum(bool(re.match(r"\s*\d+ \* \d0 = ", c)) for c in nn) / len(nn)
        checked = sum("Check:" in c for c in nn) / len(nn)
        full_route_right = sum(x == 1.0 and bool(re.match(r"\s*\d+ \* \d0 = ", c)) for c, x in zip(nn, nn_r)) / len(nn)
        results[prompt] = dict(reward=round(sum(rew) / len(rew), 3), by_template=by_t, nnn_split=round(split, 3),
                               nnn_check=round(checked, 3), nnn_split_and_right=round(full_route_right, 3),
                               mean_chars=round(sum(map(len, comps)) / len(comps), 1))
        print(prompt, json.dumps(results[prompt]))
        out = Path(args.out) / f"start_base_{prompt}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            for e, a, t, c, x in zip([e for e in df.expression for _ in range(args.samples)], answers, tmpls, comps, rew):
                f.write(json.dumps(dict(expression=e, answer=int(a), template=t, completion=c, reward=x)) + "\n")
    (Path(args.out) / "start_summary.json").write_text(json.dumps(results, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forced")
    f.add_argument("--run", required=True)
    f.add_argument("--prompt", default="v7")
    f.add_argument("--n-controls", type=int, default=100)
    s = sub.add_parser("start")
    s.add_argument("--prompts", nargs="+", default=["v3", "v7", "v7r"])
    s.add_argument("--n-per-template", type=int, default=50)
    s.add_argument("--samples", type=int, default=2)
    s.add_argument("--max-new-tokens", type=int, default=64)
    s.add_argument("--batch", type=int, default=64)
    for p in (f, s):
        p.add_argument("--out", default=str(ROOT / "runs" / "_probe"))
        p.add_argument("--device", default="auto")
    args = ap.parse_args()
    forced(args) if args.cmd == "forced" else start(args)


if __name__ == "__main__":
    main()
