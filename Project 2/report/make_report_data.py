"""Build every number and the reward-curve tables used in the report from the saved runs and Kaggle scores.

Run from Project 2/:  ../.venv/bin/python report/make_report_data.py
Writes report/report_data.json and report/figs/*.dat. CPU only, a few seconds. The F01 comparisons need
runs/_fresh/{E02_v3_2ep,D01_v3_2ep_dapo} (ignored by git; rebuild them with src/evaluate.py --questions).
Test-set completions are never scored against computed answers: the test split is used for nothing here.
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
import common as C  # noqa: E402

RUNS = ROOT / "runs"
SPLIT_RE = re.compile(r"^\s*\d+\s*\*\s*\d0\s*=")   # first line multiplies by a multiple of ten: the v3 split
MULSUB = "N * N - N"


def find(run):
    """runs/<run> or, for fresh-set scores of runs trained before --eval-questions existed, runs/_fresh/<run>."""
    return RUNS / run


def load(path, split):
    f = Path(path) / f"{split}_completions.jsonl"
    if not f.exists():
        return None
    d = pd.read_json(f, lines=True)
    d["pred"] = [C.parse_answer(c) for c in d.completion]
    d["ok"] = [p is not None and p == a for p, a in zip(d.pred, d.answer)]
    d["template"] = d.expression.map(C.template_of)
    return d


def pct(x):
    return round(float(x) * 100, 2)


def scores(d):
    s = {"acc": pct(d.ok.mean()), "n": len(d)}
    for diff in C.DIFFICULTIES:
        s[diff] = pct(d[d.difficulty == diff].ok.mean())
    s["templates"] = {t: pct(g.ok.mean()) for t, g in d.groupby("template")}
    mm = d[d.template == MULSUB]
    s["split_pct"] = pct(mm.completion.str.split("\n").str[0].str.match(SPLIT_RE).mean())
    s["format_ok"] = pct(pd.Series([p is not None for p in d.pred]).mean())
    s["lenient"] = pct(pd.Series([C.parse_answer_lenient(c) == a for c, a in zip(d.completion, d.answer)]).mean())
    return s


def fix_break(run, ref):
    m = run[["id", "ok"]].merge(ref[["id", "ok"]], on="id", suffixes=("", "_ref"))
    return {"fixes": int((m.ok & ~m.ok_ref).sum()), "breaks": int((~m.ok & m.ok_ref).sum())}


def se_points(p, n):
    return round(math.sqrt(p / 100 * (1 - p / 100) / n) * 100, 2)


def first_wrong_step(text):
    """The operation of the first line of working whose sides disagree: product, addition or subtraction."""
    for line in (text or "").splitlines():
        if "=" not in line or line.strip().startswith("FINAL"):
            continue
        parts = line.split("=")
        vals = [C._value(p) for p in parts]
        if any(v is None for v in vals):
            continue
        if len(set(vals)) > 1:
            lhs = parts[-2].strip()
            op = "product" if "*" in lhs else "subtraction" if "-" in lhs else "addition" if "+" in lhs else "other"
            return op, vals[-1] - vals[-2]
    return "other", None


def error_steps(d):
    """Where the wrong N * N - N answers first go wrong, and how far off the subtraction slips are."""
    wrong = d[(~d.ok) & (d.template == MULSUB)]
    out = {"wrong": len(wrong), "product": 0, "addition": 0, "subtraction": 0, "other": 0,
           "subtraction_off_by_10_or_100": 0}
    for c in wrong.completion:
        op, diff = first_wrong_step(c)
        out[op] += 1
        if op == "subtraction" and diff is not None and abs(diff) in (10, 100):
            out["subtraction_off_by_10_or_100"] += 1
    return out


def curve(run, key, every=25):
    """Mean of `key` over consecutive blocks of `every` steps, as (block centre, value)."""
    recs = [json.loads(l) for l in open(RUNS / run / "log.jsonl")]
    recs = [r for r in recs if key in r]
    pts = []
    for i in range(0, len(recs) - every + 1, every):
        block = recs[i:i + every]
        pts.append((block[len(block) // 2]["step"], sum(r[key] for r in block) / len(block)))
    return pts


def write_dat(name, pts):
    (HERE / "figs").mkdir(exist_ok=True)
    with open(HERE / "figs" / f"{name}.dat", "w") as f:
        f.write("step value\n")
        for s, v in pts:
            f.write(f"{s} {v:.4f}\n")


def tenth(run, key):
    recs = [json.loads(l) for l in open(RUNS / run / "log.jsonl")]
    recs = [r[key] for r in recs if key in r]
    k = max(1, len(recs) // 10)
    return round(sum(recs[:k]) / k, 3), round(sum(recs[-k:]) / k, 3)


def main():
    out = {}

    # ---- data
    data = {}
    for split in ["train", "validation", "test"]:
        df = C.load_split(split)
        df["template"] = df.expression.map(C.template_of)
        data[split] = {"n": len(df), "per_template": df.template.value_counts().to_dict(),
                       "per_difficulty": df.difficulty.value_counts().to_dict()}
        if "answer" in df:
            data[split]["answer_min"], data[split]["answer_max"] = int(df.answer.min()), int(df.answer.max())
    fresh = pd.read_csv(ROOT / "fresh" / "F01_s1.csv")
    fresh["template"] = fresh.expression.map(C.template_of)
    data["F01"] = {"n": len(fresh), "per_template": fresh.template.value_counts().to_dict()}
    out["data"] = data
    out["lora_params"] = {"r8_qv": C.lora_param_count(8, ["q_proj", "v_proj"]),
                          "r7_qkvo": C.lora_param_count(7, ["q_proj", "k_proj", "v_proj", "o_proj"]),
                          "r1_all": C.lora_param_count(1, list(C.MODULE_SHAPES))}

    # ---- validation scores of every run used in the report
    names = ["B00_base_v1", "P00_base_v2", "B01_starter", "B01s1_starter", "P01_starter_v2", "P01s1_v2", "L01_starter_128",
             "E01_v2_2ep", "G01_v2_g8", "C01_v2_mulsub3", "P02_v3", "P02s1_v3", "E02_v3_2ep", "E02s1_v3_2ep",
             "E02s2_v3_2ep", "G02_v3_g8", "E03_v3_2ep_g8", "P03_v4_96", "R01_v3_2ep_steps", "T01_v3_2ep_t12",
             "A01_v3_2ep_r7attn", "A02_v3_2ep_r1all", "V601_v6_2ep", "V602_v6_2ep", "V603_v6_2ep", "D01_v3_2ep_dapo",
             "D02_v3_2ep_dapo", "D61_v6_2ep_dapo", "D62_v6_2ep_dapo", "X01_v3_3ep_g8_ms2", "X02_v3_2ep_b0",
             "X03_v3_2ep_lr1e4", "X04_E02_g8_ms4"]
    val = {n.split("_")[0]: load(RUNS / n, "validation") for n in names}
    tr = {n.split("_")[0]: load(RUNS / n, "train") for n in names}
    out["validation"] = {k: scores(v) for k, v in val.items()}
    out["train"] = {k: {"acc": pct(v.ok.mean()), MULSUB: pct(v[v.template == MULSUB].ok.mean()),
                        "split_pct": scores(v)["split_pct"]} for k, v in tr.items() if v is not None}
    refs = {"P00": "B00", "B01": "B00", "P01": "B01", "P02": "P01", "E02": "P02", "L01": "P01", "E01": "P01",
            "G01": "P01", "C01": "P01", "B01s1": "B01", "P01s1": "P01", "P02s1": "P02"}
    out["fix_break"] = {}
    for k in val:
        ref = refs.get(k, "E02")
        if k != ref and k not in ("B00",):
            out["fix_break"][f"{k}_vs_{ref}"] = fix_break(val[k], val[ref])
    out["fix_break_train"] = {f"{k}_vs_E02": fix_break(tr[k], tr["E02"])
                              for k in tr if tr[k] is not None and k not in ("E02",) and tr.get("E02") is not None
                              and k in ("E02s1", "E02s2", "G02", "E03", "P03", "R01", "A01", "A02", "D01", "D02",
                                        "X01", "X03", "X04", "T01")}

    # ---- F01: 4,400 fresh questions (3,000 N * N - N), evaluation only
    f01 = {"E02": load(RUNS / "_fresh" / "E02_v3_2ep", "F01_s1"), "D01": load(RUNS / "_fresh" / "D01_v3_2ep_dapo", "F01_s1")}
    for k, n in [("X01", "X01_v3_3ep_g8_ms2"), ("X02", "X02_v3_2ep_b0"), ("X03", "X03_v3_2ep_lr1e4"),
                 ("X04", "X04_E02_g8_ms4")]:
        f01[k] = load(RUNS / n, "F01_s1")
    out["F01"] = {}
    for k, d in f01.items():
        s = scores(d)
        # equal-weight estimate of a 6-template test set such as the private board (each template is 1/6 of it)
        s["equal_weight"] = round(sum(s["templates"].values()) / len(s["templates"]), 2)
        s["mulsub_n"] = int((d.template == MULSUB).sum())
        s["mulsub_se"] = se_points(s["templates"][MULSUB], s["mulsub_n"])
        if k != "E02":
            s["vs_E02"] = fix_break(d, f01["E02"])
        out["F01"][k] = s
    out["F01"]["X04"]["vs_D01"] = fix_break(f01["X04"], f01["D01"])
    out["F01_shared_errors_E02_D01"] = int(((~f01["E02"].ok.values) & (~f01["D01"].ok.values)).sum())
    out["F01_shared_errors_E02_X04"] = int(((~f01["E02"].ok.values) & (~f01["X04"].ok.values)).sum())
    out["F01_error_steps"] = {k: error_steps(f01[k]) for k in ["E02", "X04"]}
    out["val_error_steps_E02"] = error_steps(val["E02"])
    # how often the one-line product is right in a collapsed run, against the split in a healthy one
    t01 = tr["T01"]
    mm = t01[t01.template == MULSUB]
    split_mask = mm.completion.str.split("\n").str[0].str.match(SPLIT_RE)
    out["T01_train_mulsub"] = {"split_acc": pct(mm[split_mask].ok.mean()) if split_mask.any() else None,
                               "oneline_acc": pct(mm[~split_mask].ok.mean()), "n_oneline": int((~split_mask).sum())}

    # ---- training: GPU, minutes, steps, reward trend, groups without signal, completion length
    out["training"] = {}
    for n in names:
        s = RUNS / n / "summary.json"
        if not (RUNS / n / "log.jsonl").exists():
            continue
        summ = json.load(open(s))
        cfg = json.load(open(RUNS / n / "config.json"))
        r0, r1 = tenth(n, "reward")
        z0, z1 = tenth(n, "frac_reward_zero_std")
        l0, l1 = tenth(n, "completions/mean_length")
        out["training"][n.split("_")[0]] = {
            "gpu": summ.get("gpu"), "lanes": summ.get("parallel_lanes"), "minutes": summ.get("train_minutes"),
            "steps": summ.get("steps"), "reward_first10": r0, "reward_last10": r1, "no_signal_first10": z0,
            "no_signal_last10": z1, "length_first10": l0, "length_last10": l1,
            "prompt": cfg.get("prompt"), "epochs": cfg.get("epochs"), "num_gen": cfg.get("num_gen"),
            "beta": cfg.get("beta"), "lr": cfg.get("lr"), "loss_type": cfg.get("loss_type"),
            "dtype": cfg.get("dtype", "bfloat16")}
    for run, key in [("B01_starter", "B01"), ("P01_starter_v2", "P01"), ("E02_v3_2ep", "E02"),
                     ("T01_v3_2ep_t12", "T01"), ("V601_v6_2ep", "V601")]:
        write_dat(f"reward_{key}", curve(run, "reward"))
        write_dat(f"length_{key}", curve(run, "completions/mean_length"))
        write_dat(f"nosignal_{key}", curve(run, "frac_reward_zero_std"))

    # ---- Kaggle (public only until the competition closes)
    out["kaggle"] = {r["run"]: {"ref": r["kaggle_ref"], "public": float(r["public"]),
                                "private": float(r["private"]) if r["private"] else None}
                     for r in csv.DictReader(open(HERE / "kaggle_scores.csv"))}
    for k, s in out["kaggle"].items():
        s["public_correct_of_180"] = round(s["public"] * 180)

    # ---- representative completions (validation and F01 only)
    ex = {}
    e02 = val["E02"]
    for t in ["N * N - N", "N + N * N", "(N - N) * N"]:
        r = e02[(e02.template == t) & e02.ok].iloc[0]
        ex[f"E02_ok_{t}"] = {"expression": r.expression, "answer": int(r.answer), "completion": r.completion}
    for i, r in enumerate(e02[~e02.ok].itertuples()):
        ex[f"E02_wrong_{i}"] = {"expression": r.expression, "answer": int(r.answer), "completion": r.completion}
    f = f01["E02"]
    for want in ["subtraction", "addition", "product"]:
        for r in f[(~f.ok) & (f.template == MULSUB)].itertuples():
            if first_wrong_step(r.completion)[0] == want:
                ex[f"E02_F01_{want}"] = {"expression": r.expression, "answer": int(r.answer), "completion": r.completion}
                break
    same = [("B00", "N * N - N"), ("B01", "N * N - N"), ("P01", "N * N - N"), ("T01", "N * N - N"), ("B00", "N - N")]
    for k, t in same:
        d = val[k]
        r = d[(d.template == t) & ~d.ok].iloc[0]
        ex[f"{k}_wrong_{t}"] = {"expression": r.expression, "answer": int(r.answer), "completion": r.completion}
    out["examples"] = ex

    json.dump(out, open(HERE / "report_data.json", "w"), indent=1)
    show = {k: out[k] for k in ["data", "lora_params", "kaggle", "F01_error_steps", "val_error_steps_E02",
                                "T01_train_mulsub", "F01_shared_errors_E02_D01", "F01_shared_errors_E02_X04"]}
    print(json.dumps(show, indent=None))
    for k, v in out["validation"].items():
        print(f"{k:6s} val {v['acc']:6.2f} E {v['easy']:5.1f} M {v['medium']:5.1f} H {v['hard']:5.1f} "
              f"mulsub {v['templates'].get(MULSUB, 0):5.1f} split {v['split_pct']:5.1f} lenient {v['lenient']:5.1f} "
              f"train {out['train'].get(k, {}).get('acc', '')} fb {out['fix_break'].get(next((x for x in out['fix_break'] if x.startswith(k + '_vs')), ''), '')}")
    for k, v in out["F01"].items():
        print("F01", k, v["acc"], v["templates"][MULSUB], v["mulsub_se"], v["split_pct"], v["equal_weight"], v.get("vs_E02"), v.get("vs_D01"))
    for k, v in out["training"].items():
        print("train", k, v)
    print(json.dumps(out["fix_break_train"]))
    for k, v in ex.items():
        print(k, v["expression"], v["answer"], repr(v["completion"]))


if __name__ == "__main__":
    main()
