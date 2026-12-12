"""Session 8 probes for a self-check of the final subtraction (prompts v7 / v7r). Inference only, no training.

probe 1 (forced check): for a trained run's own completions on labelled sets (validation, training set, fresh-420),
    feed the working up to and including the final subtraction, append "Check: <result> + <subtracted> =", and let
    the run's adapter continue greedily. Measures whether the check line gives the true sum (catches the slip) or
    copies the number subtracted from (rubber stamp), and whether the model then fixes the answer. Controls are
    correct completions, where a check that "fails" would break a right answer.
probe 2 (starting reward): the frozen base model with v3 against v7 / v7r on a fixed sample of training questions,
    sampled as GRPO samples (temperature 1, 64 tokens), scored with the starter reward. A lower start than v3 is
    what made v6 collapse under GRPO.

probe 3 (W00, subtraction routes): see routes() below.

    python src/probe_check.py forced --run E02_v3_2ep --prompt v7 --out runs/_probe
    python src/probe_check.py start --prompts v3 v7 v7r --n-per-template 50 --samples 2 --out runs/_probe
    python src/probe_check.py routes --run E02_v3_2ep --source train --routes v3 v6 v8 v8l
    python src/probe_check.py routes --run E02_v3_2ep --source F01_s1 --no-free     # 3,000 unseen questions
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
from evaluate import generate, load_model, pick_device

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


# ---------------------------------------------------------------- W00: subtraction routes
# Each route is the working after the products of "a * b - c", as stages. A stage forces the left-hand side of one
# operation (built from the numbers the model itself wrote before) and reads the number the model writes after the
# "=". new_line says whether the stage starts a line. env holds T (tens product), U (units product, None when b ends
# in 0), c, and every number read so far; true(env) is what a correct step would give from those same numbers, so a
# stage is scored on its own, whatever came before.
def _sum_stage():
    return dict(var="S", new_line=True, skip=lambda e: e["U"] is None, skip_value=lambda e: e["T"],
                text=lambda e: f"{e['T']} + {e['U']} =", true=lambda e: e["T"] + e["U"])


ROUTES = {
    # E02's own route: T + U = S, then S - c = R.
    "v3": [_sum_stage(),
           dict(var="R", new_line=True, text=lambda e: f"{e['S']} - {e['c']} =", true=lambda e: e["S"] - e["c"])],
    # v6: T - c = X (a round minuend), then X + U = R.
    "v6": [dict(var="X", new_line=True, text=lambda e: f"{e['T']} - {e['c']} =", true=lambda e: e["T"] - e["c"]),
           dict(var="R", new_line=True, skip=lambda e: e["U"] is None, skip_value=lambda e: e["X"],
                text=lambda e: f"{e['X']} + {e['U']} =", true=lambda e: e["X"] + e["U"])],
    # v8: S - c = A + B = R on one line, A = S - 100 and B = 100 - c.
    "v8": [_sum_stage(),
           dict(var="A", new_line=True, text=lambda e: f"{e['S']} - {e['c']} =", true=lambda e: e["S"] - 100),
           dict(var="B", new_line=False, text=lambda e: " +", true=lambda e: 100 - e["c"]),
           dict(var="R", new_line=False, text=lambda e: " =", true=lambda e: e["A"] + e["B"])],
    # v8l: the same route, one operation per line.
    "v8l": [_sum_stage(),
            dict(var="A", new_line=True, text=lambda e: f"{e['S']} - 100 =", true=lambda e: e["S"] - 100),
            dict(var="B", new_line=True, text=lambda e: f"100 - {e['c']} =", true=lambda e: 100 - e["c"]),
            dict(var="R", new_line=True, text=lambda e: f"{e['A']} + {e['B']} =", true=lambda e: e["A"] + e["B"])],
}

# A completion follows a route when its lines after the products have the route's shape (numbers not checked).
N_ = r"\s*-?\d+\s*"
ROUTE_SHAPE = {
    "v3": [rf"^{N_}\+{N_}={N_}$", rf"^{N_}-{N_}={N_}$"],
    "v6": [rf"^{N_}-{N_}={N_}$", rf"^{N_}\+{N_}={N_}$"],
    "v8": [rf"^{N_}\+{N_}={N_}$", rf"^{N_}-{N_}={N_}\+{N_}={N_}$"],
    "v8l": [rf"^{N_}\+{N_}={N_}$", rf"^{N_}-\s*100\s*={N_}$", rf"^\s*100\s*-{N_}={N_}$", rf"^{N_}\+{N_}={N_}$"],
}
PRODUCT_LINE = re.compile(r"^\s*(\d+)\s*\*\s*(\d+)\s*=\s*(-?\d+)\s*$")


def follows(route, completion):
    lines = [l for l in completion.split("\n") if l.strip()]
    k = 0
    while k < len(lines) and PRODUCT_LINE.match(lines[k]):
        k += 1
    shape = ROUTE_SHAPE[route]
    body = lines[k:-1]   # between the products and FINAL
    if k == 1 and route in ("v3", "v8", "v8l"):   # no units product: no sum line
        shape = shape[1:]
    if k == 1 and route == "v6":
        shape = shape[:1]
    return 1 <= k <= 2 and len(body) == len(shape) and all(re.match(r, l) for r, l in zip(shape, body))


def first_int(text):
    m = re.match(r"\s*(-?\d[\d,]*)", text)
    return int(m.group(1).replace(",", "")) if m else None


def routes(args):
    """W00. For every "N * N - N" question the run has completions for, take the run's own product lines (the v3
    split, which every route keeps), then for each route force its stages one by one and read the model's numbers.
    Reports each stage's accuracy, the share right from the products to the answer, and the same with only questions
    whose products are right. The v3 route redoes what the run actually wrote, so its answers must agree with the
    saved completions (a check of the forcing). Unless --no-free, it also lets the model write freely under each
    route's prompt, greedily (as at inference) and sampled (as GRPO starts from it), and counts how often it follows
    the route and gets the answer right: what continued GRPO from this adapter would start with."""
    device = pick_device(args.device)
    run = ROOT / "runs" / args.run
    src = run / f"{args.source}_completions.jsonl"
    if not src.exists():
        src = ROOT / "runs" / "_fresh" / args.run / f"{args.source}_completions.jsonl"
    rows = [r for r in completions(src) if r["template"] == "N * N - N"]
    items = []
    for r in rows:
        a, b, c = map(int, re.findall(r"\d+", r["expression"]))
        lines = r["completion"].split("\n")
        prods = []
        for l in lines[:2]:
            m = PRODUCT_LINE.match(l)
            if m and int(m.group(1)) == a and int(m.group(2)) in (b - b % 10, b % 10) and int(m.group(2)):
                prods.append((int(m.group(2)), int(m.group(3)), l))
            else:
                break
        tens = [p for p in prods if p[0] == b - b % 10]
        units = [p for p in prods if p[0] == b % 10 and b % 10]
        if not tens or (b % 10 and not units):
            continue   # not the usual split: cannot be forced the same way
        pre = tens[0][2] + "\n" + (units[0][2] + "\n" if units else "")
        items.append(dict(row=r, a=a, b=b, c=c, prefix=pre, T=tens[0][1], U=units[0][1] if units else None,
                          products_ok=tens[0][1] == a * (b - b % 10) and (not units or units[0][1] == a * (b % 10))))
    print(f"{args.run} on {args.source}: {len(items)} of {len(rows)} N * N - N completions have the usual split")
    if args.limit:
        items = items[:args.limit]
    tok, model = load_model(str(run / "adapter"), device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for route in args.routes:
        envs = [dict(T=it["T"], U=it["U"], c=it["c"]) for it in items]
        texts = [it["prefix"] for it in items]
        stage_ok = {}
        for st in ROUTES[route]:
            todo = []
            for k, e in enumerate(envs):
                if st.get("skip") and st["skip"](e):
                    e[st["var"]] = st["skip_value"](e)
                else:
                    todo.append(k)
            if not todo:
                continue
            for k in todo:   # a new line follows the previous stage's number; the products already end in a newline
                sep = "\n" if st["new_line"] and not texts[k].endswith("\n") else ""
                texts[k] += sep + st["text"](envs[k])
            conts = continue_greedy(tok, model, [(items[k]["row"]["expression"], texts[k]) for k in todo], route,
                                    device, max_new_tokens=8, batch=args.batch)
            oks = []
            for k, cont in zip(todo, conts):
                v = first_int(cont)
                oks.append(v is not None and v == st["true"](envs[k]))
                envs[k][st["var"]] = v if v is not None else -10**9
                texts[k] += f" {v}"
                if route == "v8" and st["var"] == "A":   # skipped the route: wrote S - c directly
                    envs[k]["A_is_direct"] = v == envs[k]["S"] - envs[k]["c"]
            stage_ok[st["var"]] = (sum(oks), len(oks))
        right = [e["R"] == it["row"]["answer"] for e, it in zip(envs, items)]
        pok = [it["products_ok"] for it in items]
        res = {"n": len(items),
               "stages": {v: f"{g}/{n} = {100 * g / n:.1f}" for v, (g, n) in stage_ok.items()},
               "after_products_all": round(100 * sum(right) / len(right), 2),
               "after_products_given_products_right": round(100 * sum(r for r, p in zip(right, pok) if p) / max(sum(pok), 1), 2),
               "n_products_right": sum(pok)}
        if route == "v8":
            res["A_written_as_S_minus_c"] = sum(e.get("A_is_direct", False) for e in envs)
        if route == "v3":   # the forcing must reproduce what the run wrote
            res["agrees_with_saved_completion"] = sum(e["R"] == it["row"]["pred"] for e, it in zip(envs, items))
        with open(out_dir / f"routes_{args.run}_{args.source}_{route}.jsonl", "w") as f:
            for e, it, t in zip(envs, items, texts):
                f.write(json.dumps(dict(expression=it["row"]["expression"], answer=it["row"]["answer"],
                                        products_ok=it["products_ok"], R=e["R"], forced=t)) + "\n")
        results[route] = {"forced": res}
        print(route, "forced", json.dumps(res), flush=True)

    if not args.no_free:
        exprs = [it["row"]["expression"] for it in items]
        answers = [it["row"]["answer"] for it in items]
        for route in args.routes:
            greedy, _ = generate(tok, model, exprs, route, args.batch, device)
            torch.manual_seed(0)
            sampled = sample(tok, model, [e for e in exprs for _ in range(args.samples)], route, args.batch, device,
                             args.max_completion)
            ans_s = [a for a in answers for _ in range(args.samples)]
            free = {}
            for name, comps, ans in (("greedy", greedy, answers), ("sampled", sampled, ans_s)):
                ok = [C.parse_answer(c) == a for c, a in zip(comps, ans)]
                fol = [follows(route, c) for c in comps]
                rew = C.reward_starter(comps, ans)
                free[name] = dict(follows=round(100 * sum(fol) / len(fol), 1), right=round(100 * sum(ok) / len(ok), 1),
                                  follows_and_right=round(100 * sum(f and o for f, o in zip(fol, ok)) / len(ok), 1),
                                  reward=round(sum(rew) / len(rew), 3),
                                  mean_chars=round(sum(map(len, comps)) / len(comps), 1))
                with open(out_dir / f"routes_{args.run}_{args.source}_{route}_free_{name}.jsonl", "w") as f:
                    for e, a, cpl, o, fl in zip([e for e in exprs for _ in range(len(comps) // len(exprs))], ans,
                                                comps, ok, fol):
                        f.write(json.dumps(dict(expression=e, answer=a, completion=cpl, right=o, follows=fl)) + "\n")
            results[route]["free"] = free
            print(route, "free", json.dumps(free), flush=True)
    (out_dir / f"routes_{args.run}_{args.source}_summary.json").write_text(json.dumps(results, indent=1))


@torch.no_grad()
def sample(tok, model, exprs, prompt, batch, device, max_new_tokens):
    """Completions sampled as GRPO samples them (temperature 1, no top-p / top-k)."""
    texts = [tok.apply_chat_template(C.build_messages(e, prompt), tokenize=False, add_generation_prompt=True)
             for e in exprs]
    comps = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                             repetition_penalty=1.0, pad_token_id=tok.pad_token_id,
                             eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")])
        comps += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return comps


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
    w = sub.add_parser("routes")
    w.add_argument("--run", default="E02_v3_2ep")
    w.add_argument("--source", default="train",
                   help="whose completions give the product lines: train, validation, or a fresh set's name (F01_s1)")
    w.add_argument("--routes", nargs="+", default=list(ROUTES), choices=list(ROUTES))
    w.add_argument("--no-free", action="store_true", help="skip the free greedy and sampled completions")
    w.add_argument("--samples", type=int, default=2)
    w.add_argument("--max-completion", type=int, default=96, help="tokens for the sampled completions")
    w.add_argument("--batch", type=int, default=64)
    w.add_argument("--limit", type=int, default=0)
    for p in (f, s, w):
        p.add_argument("--out", default=str(ROOT / "runs" / "_probe"))
        p.add_argument("--device", default="auto")
    args = ap.parse_args()
    {"forced": forced, "start": start, "routes": routes}[args.cmd](args)


if __name__ == "__main__":
    main()
