"""SFT warm start for GRPO, using only the provided training questions and answers.

No reasoning trace is written by code: the frozen base model samples its own working for each training question
under the prompt, and a sample is kept only when its final answer equals the provided answer (and, for
"N * N - N", when it ends in the prompt's subtraction format). The kept samples are the SFT targets.

Stages, in one run:
  1. gate     greedy base completions of the 300 "N * N - N" training questions under v3 and under the new prompt;
              stop unless the new format gets its last subtraction right more often
  2. collect  sample and filter traces for every training question
  3. train    SFT of a new LoRA adapter (same layout as GRPO's) on the kept traces
  4. evaluate validation, train and test: the SFT-only result the report needs

    python src/sft.py --out runs/S01_sft

Writes gate.json, traces.jsonl, adapter/, the completions and summaries, and sft_summary.json (last, so that
train_grpo.py --init-adapter knows the adapter is ready). GATE_FAILED or FAILED mark a run with no adapter.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # see evaluate.py

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

import common as C
import evaluate as E

RANK, ALPHA, DROPOUT, TARGETS = 8, 16, 0.05, ["q_proj", "v_proj"]  # the final GRPO layout
HARD = "N * N - N"
MIN_ON_FORMAT = 0.25   # gate: share of greedy answers in the format, so that its accuracy can be measured
MIN_GAIN = 0.03        # gate: last-subtraction accuracy over v3's direct subtraction
MIN_COVERAGE = 0.5     # share of "N * N - N" questions with at least one kept trace


def stage_accuracy(expressions, completions, matcher):
    """(share of completions in the format, share of those whose last subtraction is right). The check compares
    the model's own numbers, x - subtrahend against y; it creates no training target."""
    hits = []
    for e, c in zip(expressions, completions):
        sub = int(e.split()[-1])
        found = matcher(c, sub)
        if found:
            hits.append(found[0] - sub == found[1])
    return len(hits) / len(expressions), (sum(hits) / len(hits) if hits else 0.0), len(hits)


def run_gate(tok, model, df, prompt, device, batch):
    out = {}
    for name, p, matcher in (("direct", "v3", C.direct_subtraction), ("split", prompt, C.hundreds_split)):
        comps, _ = E.generate(tok, model, df.expression.tolist(), p, batch, device)
        share, acc, n = stage_accuracy(df.expression, comps, matcher)
        exact = sum(C.parse_answer(c) == a for c, a in zip(comps, df.answer)) / len(df)
        out[name] = {"prompt": p, "on_format": round(share, 4), "subtraction_accuracy": round(acc, 4),
                     "n_on_format": n, "answer_accuracy": round(exact, 4)}
        print(f"[progress] gate {name} ({p}): on format {share:.1%}, subtraction right {acc:.1%} of {n}, "
              f"answers right {exact:.1%}", flush=True)
    out["passed"] = (out["split"]["on_format"] >= MIN_ON_FORMAT and
                     out["split"]["subtraction_accuracy"] >= out["direct"]["subtraction_accuracy"] + MIN_GAIN)
    return out


@torch.no_grad()
def sample(tok, model, expressions, prompt, n, batch, device, temperature):
    """n sampled completions per expression (a list of lists), at most 128 new tokens."""
    out = []
    for i in range(0, len(expressions), batch):
        texts = [tok.apply_chat_template(C.build_messages(e, prompt), tokenize=False, add_generation_prompt=True)
                 for e in expressions[i:i + batch]]
        enc = tok(texts, return_tensors="pt", padding=True).to(device)
        gen = model.generate(
            **enc, max_new_tokens=E.MAX_NEW_TOKENS, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
            repetition_penalty=1.0, num_return_sequences=n, pad_token_id=tok.pad_token_id,
            eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")])
        comps = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [comps[j:j + n] for j in range(0, len(comps), n)]
        print(f"[progress] collect {len(out)}/{len(expressions)} questions x {n} samples", flush=True)
    return out


def usable(completion, expression, answer):
    if C.parse_answer(completion) != answer:
        return False
    if C.template_of(expression) != HARD:
        return True
    return C.hundreds_split(completion, int(expression.split()[-1])) is not None


def collect(tok, model, df, args, device):
    """{row id: up to --keep distinct usable completions}; questions with none get a second, larger round."""
    kept = {i: [] for i in df.id}
    todo = df
    for n in (args.samples, args.retry_samples):
        if not len(todo) or not n:
            break
        groups = sample(tok, model, todo.expression.tolist(), args.prompt, n,
                        max(1, args.gen_sequences // n), device, args.temperature)
        for r, comps in zip(todo.itertuples(), groups):
            good = dict.fromkeys(c.strip() for c in comps if usable(c, r.expression, r.answer))
            kept[r.id] = list(good)[:args.keep]
        todo = df[[not kept[i] for i in df.id]]
    return kept


def train(tok, df, kept, args, out, device):
    rows = [(C.build_messages(r.expression, args.prompt), c) for r in df.itertuples() for c in kept[r.id]]
    ds = Dataset.from_dict({"prompt": [p for p, _ in rows],
                            "completion": [[{"role": "assistant", "content": c}] for _, c in rows]})
    cuda = device == "cuda"
    model = AutoModelForCausalLM.from_pretrained(C.BASE_MODEL, dtype=torch.bfloat16 if cuda else torch.float32)
    lora = LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT, target_modules=TARGETS, task_type="CAUSAL_LM")
    cfg = SFTConfig(output_dir=str(out / "trainer"), num_train_epochs=args.epochs, max_steps=args.max_steps,
                    per_device_train_batch_size=args.batch, learning_rate=args.lr, lr_scheduler_type="cosine",
                    warmup_steps=20, logging_steps=20, save_strategy="no", bf16=cuda, gradient_checkpointing=False,
                    max_length=None, seed=args.seed, report_to=[], disable_tqdm=True)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)
    n_train = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    assert n_train == C.lora_param_count(RANK, TARGETS) <= C.PARAM_LIMIT, n_train
    print(f"[progress] sft on {len(rows)} traces, {n_train:,} trainable parameters", flush=True)
    t0 = time.time()
    trainer.train()
    trainer.model.save_pretrained(out / "adapter")
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    return trainer.model.eval(), {"traces": len(rows), "lora_params": n_train, "steps": trainer.state.global_step,
                                  "train_minutes": round((time.time() - t0) / 60, 1),
                                  "final_loss": losses[-1] if losses else None}


def run(args, out):
    set_seed(args.seed)
    device = E.pick_device("auto")
    config = {**vars(args), "base_model": C.BASE_MODEL, "rank": RANK, "alpha": ALPHA, "dropout": DROPOUT,
              "targets": ",".join(TARGETS), "device": device,
              "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device,
              "parallel_lanes": int(os.environ.get("P2_LANES", 1))}
    (out / "config.json").write_text(json.dumps(config, indent=1))

    df = C.load_split("train")
    hard = df[df.expression.map(C.template_of) == HARD]
    if args.limit:
        df, hard = df.head(args.limit), hard.head(args.limit)
    tok, base = E.load_model(None, device)

    gate = run_gate(tok, base, hard, args.prompt, device, args.eval_batch)
    (out / "gate.json").write_text(json.dumps(gate, indent=1))
    if not gate["passed"] and not (args.skip_format_gate or args.ignore_gate):
        (out / "GATE_FAILED").write_text("the new format does not beat direct subtraction\n")
        print("gate failed: stopping before collecting traces")
        return

    # traces are for every training question, in the order of the data
    kept = collect(tok, base, df, args, device)
    with open(out / "traces.jsonl", "w") as f:
        for r in df.itertuples():
            for c in kept[r.id]:
                f.write(json.dumps({"id": r.id, "expression": r.expression, "completion": c}) + "\n")
    coverage = {t: round(sum(bool(kept[i]) for i in g.id) / len(g), 4)
                for t, g in df.groupby(df.expression.map(C.template_of))}
    print(f"[progress] questions with a kept trace, by template: {coverage}", flush=True)
    if coverage.get(HARD, 0) < MIN_COVERAGE and not args.ignore_gate:
        (out / "GATE_FAILED").write_text(f"only {coverage.get(HARD, 0):.0%} of {HARD} questions have a trace\n")
        print("gate failed: too few traces")
        return
    del base
    if device == "cuda":
        torch.cuda.empty_cache()

    model, stats = train(AutoTokenizer.from_pretrained(C.BASE_MODEL), df, kept, args, out, device)
    vtok = AutoTokenizer.from_pretrained(C.BASE_MODEL, padding_side="left")
    scores = {}
    for split in ("validation", "train", "test"):
        if split == "test" and args.limit:
            continue
        s = E.evaluate_split(vtok, model, split, args.prompt, out, device, args.eval_batch, args.limit)
        scores.update({f"{split}_{k}": s[k] for k in ("accuracy", "acc_easy", "acc_medium", "acc_hard", "truncated")
                       if k in s})
    summary = {"run": out.name, "coverage": coverage, **stats, **scores}
    (out / "sft_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="v7", choices=list(C.PROMPTS))
    ap.add_argument("--samples", type=int, default=8, help="samples per question in the first round")
    ap.add_argument("--retry-samples", type=int, default=32, help="samples for questions with no usable trace")
    ap.add_argument("--keep", type=int, default=2, help="most traces kept per question")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--gen-sequences", type=int, default=256, help="sequences generated at once")
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke tests)")
    ap.add_argument("--skip-format-gate", action="store_true",
                    help="run despite a failed format gate; the trace coverage check still applies")
    ap.add_argument("--ignore-gate", action="store_true", help="smoke tests only")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for marker in ("FAILED", "GATE_FAILED", "sft_summary.json"):
        (out / marker).unlink(missing_ok=True)
    try:
        run(args, out)
    except BaseException:
        (out / "FAILED").touch()
        raise


if __name__ == "__main__":
    main()
