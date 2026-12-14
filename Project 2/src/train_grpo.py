"""GRPO training of a LoRA adapter on Qwen2.5-0.5B-Instruct (base weights frozen).

The defaults reproduce the course's described starter configuration: LoRA rank 8 on
q_proj and v_proj in all 24 layers (540,672 parameters), the starter reward (1 / 0.1 / 0),
4 completions per question, 64 completion tokens and a small KL penalty.

    python src/train_grpo.py --out runs/B01_starter
    python src/train_grpo.py --out runs/_smoke --limit 8 --max-steps 2 --eval-limit 12   # Mac smoke test
    python src/train_grpo.py --out runs/W81_v8_from_E02 --init-adapter runs/E02_v3_2ep/adapter --prompt v8

--init-adapter continues GRPO from a trained adapter instead of a fresh one (session 8, W61 to W82). The LoRA
layout (rank, alpha, dropout, targets) is read from that adapter, so the parameter count stays the same. TRL then
keeps a frozen copy of the starting adapter (named "ref") and measures the KL penalty against it, i.e. against the
starting model, not the base model; that copy is not trainable and is not saved with the new adapter.

A run directory gets config.json, log.jsonl (one line per logged step: reward, KL, length,
...), adapter/ (the LoRA weights), validation_* and test_* completions and summaries,
submission.csv (ready for Kaggle) and summary.json. Checkpoints go to trainer/; re-running the same command resumes from the latest.
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # see evaluate.py

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

import common as C
import evaluate as E


class JsonlLogger(TrainerCallback):
    """Appends every log to log.jsonl and prints one short progress line (read by 'submit.sh status')."""

    def __init__(self, path):
        self.path = path
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs:
            return
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": state.global_step, **logs}) + "\n")
        if "reward" in logs:
            done, total = state.global_step, max(state.max_steps, 1)
            mins = (time.time() - self.t0) / 60
            eta = mins / max(done, 1) * (total - done)
            print(f"[progress] step {done}/{total} reward {logs['reward']:.3f} kl {logs.get('kl', 0):.4f} "
                  f"len {logs.get('completions/mean_length', 0):.0f} | {mins:.1f} min, eta {eta:.0f} min", flush=True)


def build_train_df(limit=0, oversample=(), holdout=0):
    """(training questions, held-out questions). --holdout keeps holdout / 6 questions of every template out of
    training (fixed sample, seed 0) to score them afterwards; --oversample repeats one template's questions."""
    df = C.load_split("train")
    if limit:
        df = df.head(limit)
    held = df.iloc[0:0]
    if holdout:
        tpl = df.expression.map(C.template_of)
        held = df.groupby(tpl, group_keys=False).sample(n=holdout // 6, random_state=0).sort_index()
        df = df.drop(held.index)
    for spec in oversample:
        key, k = spec.split("=")
        part = df[df.expression.map(C.template_of) == C.TEMPLATE_KEYS[key]]
        df = pd.concat([df] + [part] * (int(k) - 1), ignore_index=True)
    return df, held

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    # LoRA
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", default="q_proj,v_proj")
    ap.add_argument("--init-adapter", default=None,
                    help="start from this trained LoRA adapter directory (e.g. runs/E02_v3_2ep/adapter); its rank, "
                         "alpha, dropout and targets replace --rank/--alpha/--dropout/--targets")
    # GRPO
    ap.add_argument("--reward", default="starter", choices=list(C.REWARDS))
    ap.add_argument("--prompt", default=C.DEFAULT_PROMPT, choices=list(C.PROMPTS))
    ap.add_argument("--num-gen", type=int, default=4, help="group size (completions per question)")
    ap.add_argument("--max-completion", type=int, default=64)
    ap.add_argument("--beta", type=float, default=0.04, help="KL penalty")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--loss-type", default="grpo", help="grpo | dapo | dr_grpo | bnpo ...")
    # optimisation
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=16, help="completions per device step (a multiple of --num-gen)")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0, help="first N training questions only (smoke tests)")
    ap.add_argument("--holdout", type=int, default=0,
                    help="keep this many training questions (a multiple of 6, equal per template) out of training and "
                         "score them at the end: an unbiased second validation set, at the cost of training data")
    ap.add_argument("--oversample", action="append", default=[], metavar="KEY=K",
                    help="repeat one template's training questions K times in total, e.g. mulsub=3 "
                         f"(keys: {', '.join(C.TEMPLATE_KEYS)}); may be given more than once")
    ap.add_argument("--eval-limit", type=int, default=0, help="validation questions to score at the end (0 = all)")
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--no-test", action="store_true", help="skip test predictions and submission.csv")
    ap.add_argument("--eval-train", action="store_true",
                    help="also score the 1,800 training questions (biased, since the model trained on them, but six "
                         "times the hard questions of validation; used to rank runs that tie on validation)")
    ap.add_argument("--eval-questions", action="append", default=[], metavar="CSV",
                    help="also score a fresh labelled set after training (evaluation only, e.g. fresh/F01_s1.csv); "
                         "writes <stem>_completions.jsonl into the run folder; may be given more than once")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.init_adapter:   # the starting adapter fixes the layout
        acfg = json.loads((Path(args.init_adapter) / "adapter_config.json").read_text())
        args.rank, args.alpha, args.dropout = acfg["r"], acfg["lora_alpha"], acfg["lora_dropout"]
        args.targets = ",".join(sorted(acfg["target_modules"]))
        assert not acfg.get("rank_pattern") and not acfg.get("alpha_pattern"), "per-layer ranks are not counted"
    targets = args.targets.split(",")
    n_lora = C.lora_param_count(args.rank, targets)
    if n_lora > C.PARAM_LIMIT:
        raise SystemExit(f"{n_lora:,} trainable parameters is over the {C.PARAM_LIMIT:,} limit")

    device = E.pick_device("auto")
    cuda = device == "cuda"
    dtype = E.model_dtype(device)   # bf16 on A100/L4, fp32 on a T4 (no bf16) and on the Mac
    cfg = {**vars(args), "base_model": C.BASE_MODEL, "lora_params": n_lora, "device": device, "dtype": str(dtype).split(".")[-1],
           "gpu": torch.cuda.get_device_name(0) if cuda else platform.processor() or device,
           "torch": torch.__version__,
           "parallel_lanes": int(os.environ.get("P2_LANES", 1))}  # runs sharing the GPU (inflates train time)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    # Training data: the provided training questions only; the prompt never sees id or difficulty.
    df, held = build_train_df(args.limit, args.oversample, args.holdout)
    if len(held):
        (out / "holdout_ids.txt").write_text("\n".join(held.id) + "\n")
    print(f"training questions per epoch: {len(df)} "
          f"({df.expression.map(C.template_of).value_counts().to_dict()})")
    ds = Dataset.from_dict({
        "prompt": [C.build_messages(e, args.prompt) for e in df.expression],
        "answer": df.answer.astype(int).tolist(),
    })

    tok = AutoTokenizer.from_pretrained(C.BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        C.BASE_MODEL, dtype=dtype)
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                      target_modules=targets, task_type="CAUSAL_LM")
    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        lora = None   # TRL takes the PeftModel as it is and adds the frozen "ref" copy for the KL term

    gcfg = GRPOConfig(
        output_dir=str(out / "trainer"),
        num_generations=args.num_gen,
        max_completion_length=args.max_completion,
        beta=args.beta,
        temperature=args.temperature,
        top_p=1.0, top_k=0, repetition_penalty=1.0,
        loss_type=args.loss_type,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="cosine",
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=1,
        bf16=dtype == torch.bfloat16,
        gradient_checkpointing=False,
        seed=args.seed,
        report_to=[],
        disable_tqdm=True,
    )
    trainer = GRPOTrainer(model=model, reward_funcs=C.REWARDS[args.reward], args=gcfg,
                          train_dataset=ds, processing_class=tok, peft_config=lora,
                          callbacks=[JsonlLogger(out / "log.jsonl")])

    if args.init_adapter:   # only the "default" adapter learns; the KL reference copy stays frozen
        for name, prm in trainer.model.named_parameters():
            if ".ref." in name:
                prm.requires_grad_(False)
    n_train = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    assert n_train == n_lora, f"trainable {n_train:,} != expected LoRA {n_lora:,}"
    print(f"trainable parameters: {n_train:,} (limit {C.PARAM_LIMIT:,})")

    resume = any((out / "trainer").glob("checkpoint-*"))
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume or None)
    train_secs = time.time() - t0
    trainer.model.save_pretrained(out / "adapter", selected_adapters=["default"])

    # Score the final adapter with the exact submission inference settings.
    model = trainer.model.eval()
    vtok = AutoTokenizer.from_pretrained(C.BASE_MODEL, padding_side="left")
    vs = E.evaluate_split(vtok, model, "validation", args.prompt, out, device, args.eval_batch, args.eval_limit)
    if not args.no_test and not args.limit:
        E.evaluate_split(vtok, model, "test", args.prompt, out, device, args.eval_batch)
    ts = None
    if args.eval_train:
        ts = E.evaluate_split(vtok, model, "train", args.prompt, out, device, args.eval_batch, args.limit)
    hs = None
    if len(held):
        hs = E.evaluate_split(vtok, model, "holdout", args.prompt, out, device, args.eval_batch, df=held)
    fresh = {}
    for qpath in args.eval_questions:   # fresh sets: evaluation only, never training or tuning on them
        stem = Path(qpath).stem
        fs = E.evaluate_split(vtok, model, stem, args.prompt, out, device, args.eval_batch, args.limit,
                              extra={"questions": qpath}, df=pd.read_csv(qpath))
        fresh[stem] = {"n": fs["n"], "accuracy": fs["accuracy"], "acc_by_template": fs["acc_by_template"]}

    logs = [json.loads(l) for l in open(out / "log.jsonl")]
    rewards = [l["reward"] for l in logs if "reward" in l]
    k = max(1, len(rewards) // 10)
    summary = {"run": out.name, "lora_params": n_train, "gpu": cfg["gpu"], "parallel_lanes": cfg["parallel_lanes"],
               "train_minutes": round(train_secs / 60, 1),
               "steps": trainer.state.global_step,
               "reward_first10pct": round(sum(rewards[:k]) / k, 4) if rewards else None,
               "reward_last10pct": round(sum(rewards[-k:]) / k, 4) if rewards else None,
               **{f"val_{key}": vs[key] for key in ("n", "accuracy", "acc_easy", "acc_medium", "acc_hard",
                                                     "format_ok", "acc_lenient_parser", "truncated") if key in vs},
               **({f"train_{key}": ts[key] for key in ("accuracy", "acc_easy", "acc_medium", "acc_hard")} if ts else {}),
               **({f"holdout_{key}": hs[key] for key in ("n", "accuracy", "acc_easy", "acc_medium", "acc_hard")} if hs else {}),
               **({"fresh": fresh} if fresh else {})}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
