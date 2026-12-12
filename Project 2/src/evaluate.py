"""Greedy evaluation and prediction: the exact inference script for submissions.

One greedy completion per question, at most 128 new tokens, a fixed prompt and the fixed
parser in common.py. No sampling, reranking or arithmetic outside the model.

    python src/evaluate.py --out runs/B00_base                       # frozen base model, validation
    python src/evaluate.py --adapter runs/B01/adapter --out runs/B01 # an adapter, validation
    python src/evaluate.py --adapter runs/B01/adapter --split test --out runs/B01   # + submission.csv

Writes <out>/<split>_completions.jsonl (every completion with its parsed answer) and
<out>/<split>_summary.json (overall, per-difficulty and per-template accuracy). On the test
split it also writes <out>/submission.csv in the sample_submission format.
"""
import argparse
import json
import os
import time
from pathlib import Path

# transformers 5 swaps some layers for GPU kernels fetched from the Hub, which fails on offline HPC jobs (HW3).
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import common as C

MAX_NEW_TOKENS = 128  # competition limit
MISSING = -999999     # written when the model gives no parsable FINAL line (scored as wrong)


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_dtype(device):
    """bf16 on GPUs with native support (compute capability 8+: A100, L4, RTX 30xx), else fp32. A T4 (7.5) has no
    bf16 and the trainer refuses it, and fp16 risks overflow with Qwen2.5, so T4 runs train and score in fp32."""
    if device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float32


def load_model(adapter, device, dtype=None):
    tok = AutoTokenizer.from_pretrained(C.BASE_MODEL, padding_side="left")
    if dtype is None:
        dtype = model_dtype(device)
    model = AutoModelForCausalLM.from_pretrained(C.BASE_MODEL, dtype=dtype).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


@torch.no_grad()
def generate(tok, model, expressions, prompt, batch_size, device, max_new_tokens=MAX_NEW_TOKENS):
    """Greedy completions in the order given. Every decoding option is set explicitly,
    because the model's generation_config would otherwise add sampling and repetition_penalty=1.1."""
    texts = [tok.apply_chat_template(C.build_messages(e, prompt), tokenize=False, add_generation_prompt=True)
             for e in expressions]
    outs, n_trunc = [], 0
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(device)
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
            temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
            pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")],
        )
        new = gen[:, enc["input_ids"].shape[1]:]
        for row in new:
            ended = (row == tok.pad_token_id).any() or (row == tok.eos_token_id).any()
            n_trunc += int(not ended)
            outs.append(tok.decode(row, skip_special_tokens=True))
    return outs, n_trunc


def score(df):
    """Accuracy overall, per difficulty and per template, plus format rate."""
    s = {"n": len(df), "accuracy": round(float(df.correct.mean()), 4),
         "format_ok": round(float(df.pred.notna().mean()), 4)}
    for d in C.DIFFICULTIES:
        s[f"acc_{d}"] = round(float(df[df.difficulty == d].correct.mean()), 4)
    s["acc_lenient_parser"] = round(float((df.pred_lenient == df.answer).fillna(False).mean()), 4)
    s["acc_by_template"] = {t: round(float(g.correct.mean()), 4) for t, g in df.groupby("template")}
    return s


def evaluate_split(tok, model, split, prompt, out, device, batch=64, limit=0, extra=None, df=None):
    """Greedy completions for one split, scored and written to <out>; returns the summary dict.
    Used by this script and at the end of every training run, so both score identically."""
    out.mkdir(parents=True, exist_ok=True)
    if df is None:   # otherwise the caller passes the questions (e.g. the held-out training questions)
        df = C.load_split(split)
    if limit:
        df = df.head(limit)
    t0 = time.time()
    comps, n_trunc = generate(tok, model, df.expression.tolist(), prompt, batch, device)
    secs = time.time() - t0

    df = df.copy()
    df["template"] = df.expression.map(C.template_of)
    df["completion"] = comps
    df["pred"] = pd.array([C.parse_answer(c) for c in comps], dtype="Int64")
    df["pred_lenient"] = pd.array([C.parse_answer_lenient(c) for c in comps], dtype="Int64")

    tag = split if not limit else f"{split}{limit}"
    with open(out / f"{tag}_completions.jsonl", "w") as f:
        for r in df.to_dict("records"):
            for k in ("pred", "pred_lenient", "answer"):
                if k in r:
                    r[k] = None if pd.isna(r[k]) else int(r[k])
            f.write(json.dumps(r) + "\n")

    summary = {"split": split, **(extra or {}), "prompt": prompt, "device": device,
               "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device,
               "batch": batch, "max_new_tokens": MAX_NEW_TOKENS, "seconds": round(secs, 1),
               "truncated": n_trunc, "mean_completion_chars": round(sum(map(len, comps)) / len(comps), 1)}
    if "answer" in df:
        df["correct"] = (df.pred == df.answer).fillna(False).astype(bool)
        summary.update(score(df))
        print(f"{split}: acc {summary['accuracy']:.4f} | easy {summary['acc_easy']:.3f} "
              f"medium {summary['acc_medium']:.3f} hard {summary['acc_hard']:.3f} | "
              f"format {summary['format_ok']:.3f} | lenient-parser acc {summary['acc_lenient_parser']:.3f} | "
              f"truncated {n_trunc} | {secs:.0f}s")
        print("by template:", summary["acc_by_template"])
    if split == "test" and not limit:
        sub = C.load_split("sample_submission")[["id"]].merge(df[["id", "pred"]], on="id", how="left")
        assert len(sub) == 600 and sub.id.is_unique
        sub["answer"] = sub.pred.fillna(MISSING).astype(int)
        sub[["id", "answer"]].to_csv(out / "submission.csv", index=False)
        summary["missing"] = int(sub.pred.isna().sum())
        print(f"wrote {out / 'submission.csv'} ({summary['missing']} without a FINAL line)")
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory; omit for the frozen base model")
    ap.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    ap.add_argument("--prompt", default=None, help="prompt name in common.PROMPTS (default: the adapter run's, else v1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke tests)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--questions", default=None,
                    help="score a CSV of id, expression, difficulty, answer instead of --split (e.g. a fresh set from "
                         "src/make_fresh.py); outputs are named after the file")
    args = ap.parse_args()

    prompt = args.prompt
    if prompt is None and args.adapter:  # use the prompt the adapter was trained with
        cfg = Path(args.adapter).parent / "config.json"
        if cfg.exists():
            prompt = json.loads(cfg.read_text()).get("prompt")
    prompt = prompt or C.DEFAULT_PROMPT

    device = pick_device(args.device)
    tok, model = load_model(args.adapter, device)
    split, df = args.split, None
    if args.questions:
        split, df = Path(args.questions).stem, pd.read_csv(args.questions)
    evaluate_split(tok, model, split, prompt, Path(args.out), device, args.batch, args.limit,
                   extra={"adapter": args.adapter, "questions": args.questions}, df=df)


if __name__ == "__main__":
    main()
