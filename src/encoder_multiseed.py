"""encoder_multiseed: re-run the pretrained-encoder experiments on additional seeds.

Reuses the exact seed-42 recipe from src/encoder_extended.py (binary triage,
flat 344-way fine codes) and src/transformer_baseline.py (five-way cause
groups): same text assembly, temporal split, hyperparameters, validation-only
early stopping. Seeds 7 and 123 are added to the archived seed 42, giving the
three-seed protocol used elsewhere in the paper.

Resumable: processed/encoder_multiseed.json is rewritten after every task, so
an interrupted run continues where it stopped.

Run:  py -3.12 src/encoder_multiseed.py           # seeds 7, 123
      py -3.12 src/encoder_multiseed.py 2024 31   # additional seeds
Writes processed/encoder_multiseed.json. Touches no other artifact.
"""
import json
import sys
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
sys.path.insert(0, str(Path(ROOT) / "src"))

from config import PROCESSED  # noqa: E402
from data_pipeline import load_raw  # noqa: E402
from text_features import clean, concat_narr  # noqa: E402

import encoder_extended as enc  # noqa: E402
import transformer_baseline as tb  # noqa: E402

OUT = PROCESSED / "encoder_multiseed.json"
DEFAULT_SEEDS = [7, 123]


def fresh_budget():
    return {"limit_seconds": enc.TRAIN_BUDGET_S, "training_s": 0.0,
            "per_task_seconds": {}, "reruns": []}


def save(out):
    OUT.write_text(json.dumps(out, indent=1))


def main(argv):
    seeds = [int(a) for a in argv] if argv else DEFAULT_SEEDS
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"], dtype=np.int64)
    iva = np.array(sp["val_idx"], dtype=np.int64)
    ite = np.array(sp["test_idx"], dtype=np.int64)
    raw = load_raw()
    assert len(raw) == len(labels), (len(raw), len(labels))
    text_s = clean(concat_narr(raw))
    texts = text_s.to_numpy()
    refs = enc.read_binary_references()

    y_all = {
        "derail": (labels["TYPE_NORM"].astype(str) == "1").to_numpy().astype(np.int64),
        "track_cause": (labels["CAUSE_GROUP"].astype(str) == "T").to_numpy().astype(np.int64),
        "human_cause": (labels["CAUSE_GROUP"].astype(str) == "H").to_numpy().astype(np.int64),
    }

    import torch
    from transformers import AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(enc.MODEL_NAME)

    out = json.loads(OUT.read_text()) if OUT.exists() else {
        "meta": {"script": "src/encoder_multiseed.py",
                 "model": enc.MODEL_NAME,
                 "hyperparameters": {"max_length": enc.MAX_LEN,
                                     "batch_size": enc.BATCH_SIZE,
                                     "max_epochs": enc.MAX_EPOCHS,
                                     "learning_rate": enc.LR,
                                     "weight_decay": enc.WEIGHT_DECAY,
                                     "warmup_fraction": enc.WARMUP_FRAC,
                                     "patience": enc.PATIENCE,
                                     "precision": "fp32"},
                 "seeds": {},
                 "aggregates": {}},
        "seeds": {}}
    out.setdefault("seeds", {})
    save(out)

    for seed in seeds:
        rec = out["seeds"].setdefault(str(seed), {})
        enc.SEED = seed

        for name in enc.BINARY_TASKS:
            if name in rec:
                print(f"[seed {seed}] binary {name}: cached, skip", flush=True)
                continue
            print(f"[seed {seed}] binary {name}: fitting ...", flush=True)
            t0 = time.time()
            task = enc.run_binary_finetune(name, y_all[name], texts, itr, iva,
                                           ite, tokenizer, device,
                                           fresh_budget(), refs, labels)
            m = task["metrics"]
            rec[name] = {"accuracy": m["accuracy"], "auroc": m["auroc"],
                         "macroF1": m["macroF1"],
                         "elapsed_seconds": round(time.time() - t0, 1)}
            save(out)
            print(f"[seed {seed}] binary {name}: acc={m['accuracy']:.4f} "
                  f"auroc={m['auroc']:.4f}", flush=True)

        if "fine_code_344" not in rec:
            print(f"[seed {seed}] fine_code_344: fitting ...", flush=True)
            lab = enc.prepare_fine_codes(raw, labels, sp)
            t0 = time.time()
            task = enc.run_fine_code_finetune(lab, texts, labels, tokenizer,
                                              device, fresh_budget())
            m, mr = task["metrics"], task["metrics_reference_basis"]
            rec["fine_code_344"] = {
                "top1_seen": m["top1_seen"], "top3_seen": m["top3_seen"],
                "top1_all": m["top1_all_rows"], "top3_all": m["top3_all_rows"],
                "macroF1_seen": m["macroF1_seen"],
                "top1_reference_basis": mr["top1_seen"],
                "top3_reference_basis": mr["top3_seen"],
                "elapsed_seconds": round(time.time() - t0, 1)}
            save(out)
            print(f"[seed {seed}] fine_code_344: top1_seen={m['top1_seen']:.4f} "
                  f"top3_seen={m['top3_seen']:.4f}", flush=True)

        if "cause_groups" not in rec:
            print(f"[seed {seed}] cause_groups (five-way): fitting ...", flush=True)
            tb.SEED = seed
            tb.OUT = PROCESSED / f"transformer_baseline_s{seed}.json"
            t0 = time.time()
            rc = tb.main()
            if rc not in (0, None) or not tb.OUT.exists():
                rec["cause_groups"] = {"ran": False, "error": f"main returned {rc}"}
            else:
                d = json.loads(tb.OUT.read_text())
                rec["cause_groups"] = {
                    "accuracy": d["metrics"]["accuracy"],
                    "macroF1": d["metrics"]["macroF1"],
                    "elapsed_seconds": round(time.time() - t0, 1),
                    "artifact": tb.OUT.name}
            save(out)
            if rec["cause_groups"].get("ran", True):
                print(f"[seed {seed}] cause_groups: acc="
                      f"{rec['cause_groups']['accuracy']:.4f} "
                      f"mF1={rec['cause_groups']['macroF1']:.4f}", flush=True)

    # ---------------- aggregate with the archived seed 42 ----------------
    def get42(task, field):
        if task == "cause_groups":
            d = json.loads((PROCESSED / "transformer_baseline.json").read_text())
            return float(d["metrics"][field])
        d = json.loads((PROCESSED / "encoder_extended.json").read_text())
        if task == "fine_code_344":
            return float(d["fine_code_344"]["metrics"][field])
        return float(d["binary_triage"][task]["metrics"][field])

    def collect(task, field):
        vals = {"42": get42(task, field)}
        for s, rec in out["seeds"].items():
            if task in rec and rec[task].get("ran", True):
                vals[s] = float(rec[task][field])
        return vals

    agg = {}
    tasks = [(t, f) for t in enc.BINARY_TASKS for f in ("accuracy", "auroc", "macroF1")]
    tasks += [("fine_code_344", f) for f in ("top1_seen", "top3_seen")]
    tasks += [("cause_groups", f) for f in ("accuracy", "macroF1")]
    for task, field in tasks:
        vals = collect(task, field)
        arr = np.array(list(vals.values()), dtype=float)
        agg[f"{task}:{field}"] = {
            "values": vals, "n_seeds": int(len(arr)),
            "mean": float(arr.mean()), "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(arr.min()), "max": float(arr.max())}
    out["aggregates"] = agg
    out["meta"]["seeds_completed"] = sorted(out["seeds"].keys(), key=int)
    save(out)
    print(f"[multiseed] wrote {OUT}", flush=True)
    for k in tasks[:6]:
        a = agg.get(f"{k[0]}:{k[1]}")
        if a:
            print(f"  {k[0]}:{k[1]} = {a['mean']:.3f} ± {a['sd']:.3f} "
                  f"(n={a['n_seeds']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
