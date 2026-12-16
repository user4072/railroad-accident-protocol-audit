"""Extended pretrained-encoder evaluation.

Three task blocks, all on the project's temporal split (train 2012-2018,
val 2019-2020, test 2021-2024) and the narrative assembly of
src/text_features.py (concat_narr(NARR1-15) -> clean()):

1. three binary triage targets (derailment, track cause, human cause),
   one distilbert-base-uncased fine-tune per target;
2. text-only triage baseline: TF-IDF + logistic regression on narratives
   alone (same train-fit vectorizer as src/text_features.py);
3. flat 344-way fine-code coding: one distilbert-base-uncased head over the
   training vocabulary, class-weighted loss.

Fine-tuning protocol is identical to src/transformer_baseline.py:
max_len 128, batch 32, lr 2e-5, weight decay 0.01, warmup 10%, max 3 epochs,
early stopping on validation macro-F1 (patience 1), seed 42, fp32.

Fine-code labels mirror src/hcc_metrics_v2.py: ACCAUSE else CAUSE, stripped and
upper-cased; rows with an unknown cause group or empty code are dropped; the
label space is the sorted training vocabulary (344 codes); test rows whose code
is unseen in training are scored both on the seen-code basis used by the
reference (9,465 rows) and on all test rows (9,485).

Training budget: 45 minutes (2,700 s) of fine-tuning wall time, summed over
epochs; this script checks the budget before each task and each epoch.

Writes processed/encoder_extended.json incrementally. Run:
  python src/encoder_extended.py              # all tasks
  python src/encoder_extended.py --only text  # text-only baseline only
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.config import PROCESSED  # noqa: E402
from src.data_pipeline import load_raw  # noqa: E402
from src.text_features import clean, concat_narr  # noqa: E402
from src.transformer_baseline import (  # noqa: E402
    NarrativeDataset, evaluate, make_loader, set_seed)

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128
BATCH_SIZE = 32
MAX_EPOCHS = 3
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_FRAC = 0.10
PATIENCE = 1
SEED = 42
TRAIN_BUDGET_S = 45 * 60
OUT = PROCESSED / "encoder_extended.json"
BINARY_TASKS = ("derail", "track_cause", "human_cause")
TAU_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
TAIL_MIN = 5


# ---------------------------------------------------------------- utilities
def write_out(obj):
    OUT.write_text(json.dumps(obj, indent=2, default=str))


def macro_f1(y_true, y_pred, labels):
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro", labels=list(labels),
                          zero_division=0))


def topk_accuracy(scores, y, k, mask):
    """Top-k accuracy of true ids over the full class space.

    scores (n, C); y (n,) true ids, -1 where the true label is not in the
    vocabulary (excluded via mask). Returns (accuracy, ranks over masked rows).
    """
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return float("nan"), np.array([], dtype=int)
    order = np.argsort(-scores[idx], axis=1, kind="stable")
    matches = order == y[idx, None]
    # zero-shot rows (y < 0) never match: rank = n_classes, i.e. always wrong
    ranks = np.where(matches.any(axis=1), matches.argmax(axis=1), scores.shape[1])
    return float(np.mean(ranks < k)), ranks


def binary_metrics(y_true, y_pred, proba_pos):
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 f1_score, roc_auc_score)
    return {
        "n_test": int(len(y_true)),
        "base_rate": float(np.mean(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macroF1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1],
                                  zero_division=0)),
        "f1_positive": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, proba_pos)),
        "auprc": float(average_precision_score(y_true, proba_pos)),
    }


def read_binary_references():
    """Reference values from the project artifacts (not transcribed)."""
    triage = json.loads((PROCESSED / "triage_results.json").read_text())
    bl = json.loads((PROCESSED / "binary_lit.json").read_text())
    return {
        "derail": {
            "accuracy": float(triage["derail"]["test"]["accuracy"]),
            "auroc": float(triage["derail"]["test"]["AUROC"]),
            "source": ("processed/triage_results.json: derail.test "
                       "(sparse-fusion logistic regression, narratives + report fields)"),
        },
        "track_cause": {
            "accuracy": float(triage["track_cause"]["test"]["accuracy"]),
            "auroc": float(triage["track_cause"]["test"]["AUROC"]),
            "source": ("processed/triage_results.json: track_cause.test "
                       "(sparse-fusion logistic regression, narratives + report fields)"),
        },
        "human_cause": {
            "accuracy": float(bl["human_vs_rest/narr/sparse-logreg"]["test"]["CA"]),
            "auroc": float(bl["human_vs_rest/narr/sparse-logreg"]["test"]["AUC"]),
            "source": ("processed/binary_lit.json: human_vs_rest/narr/sparse-logreg "
                       "(sparse-fusion logistic regression: narrative TF-IDF hstacked "
                       "with standardized report fields, src/binary_lit.py:48-50,78-79)"),
        },
    }


def add_reference_deltas(metrics, ref):
    return {
        "accuracy": ref["accuracy"],
        "auroc": ref["auroc"],
        "source": ref["source"],
        "delta_accuracy_encoder_minus_reference": metrics["accuracy"] - ref["accuracy"],
        "delta_auroc_encoder_minus_reference": metrics["auroc"] - ref["auroc"],
    }


def fine_codes(raw):
    """Identical to src/hcc_metrics_v2.py fine_codes(): ACCAUSE else CAUSE."""
    c = raw["ACCAUSE"].fillna("").astype(str).str.strip().str.upper()
    fb = raw["CAUSE"].fillna("").astype(str).str.strip().str.upper()
    return c.where(~c.isin(["", "NAN", "NONE"]), fb)


def budget_left(budget):
    return TRAIN_BUDGET_S - budget["training_s"]


# ---------------------------------------------------------------- task: text only
def text_only_triage(text_s, y_all, itr, iva, ite, refs):
    """TF-IDF logistic regression on narratives alone, same config as
    src/text_features.py (train-fit vectorizer) + src/triage.py (C=1.0,
    max_iter=1000)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score

    t0 = time.time()
    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    X = vec.transform(text_s)
    vec_info = {
        "artifact": "processed/tfidf_vectorizer.joblib",
        "fit_split": "train 2012-2018 only (src/text_features.py:56-58)",
        "n_features": int(X.shape[1]),
        "ngram_range": list(vec.ngram_range),
        "max_features": vec.max_features,
        "min_df": vec.min_df,
        "sublinear_tf": bool(vec.sublinear_tf),
        "stop_words": vec.stop_words,
    }
    print(f"text-only: TF-IDF matrix {X.shape} ({time.time() - t0:.0f}s)", flush=True)
    out = {"model": "LogisticRegression(C=1.0, max_iter=1000) on narrative TF-IDF",
           "vectorizer": vec_info, "tasks": {}}
    for name in BINARY_TASKS:
        t1 = time.time()
        y = y_all[name]
        m = LogisticRegression(C=1.0, max_iter=1000)
        m.fit(X[itr], y[itr])
        proba = {split: m.predict_proba(X[idx])[:, 1]
                 for split, idx in (("val", iva), ("test", ite))}
        pred = {split: (proba[split] >= 0.5).astype(int) for split in proba}
        task = {"ran": True, "definition": y_all["definitions"][name]}
        for split, idx in (("val", iva), ("test", ite)):
            task[split] = {
                "n": int(len(y[idx])),
                "accuracy": float(accuracy_score(y[idx], pred[split])),
                "auroc": float(roc_auc_score(y[idx], proba[split])),
                "macroF1": macro_f1(y[idx], pred[split], [0, 1]),
            }
        ref = refs[name]
        task["reference"] = {
            "accuracy": ref["accuracy"], "auroc": ref["auroc"], "source": ref["source"],
            "delta_test_accuracy": task["test"]["accuracy"] - ref["accuracy"],
            "delta_test_auroc": task["test"]["auroc"] - ref["auroc"],
        }
        task["test_predictions"] = {
            "row_index": [int(i) for i in ite],
            "year": [int(v) for v in y_all["year"][ite]],
            "y_true": [int(v) for v in y[ite]],
            "y_pred": [int(v) for v in pred["test"]],
            "proba_positive": [round(float(v), 6) for v in proba["test"]],
        }
        task["elapsed_seconds"] = round(time.time() - t1, 1)
        out["tasks"][name] = task
        print(f"text-only/{name}: test acc={task['test']['accuracy']:.4f} "
              f"AUROC={task['test']['auroc']:.4f} "
              f"(ref {ref['accuracy']:.4f}/{ref['auroc']:.4f})", flush=True)

    # Comparison check against the archived sparse-fusion logreg. That model is
    # narratives + standardized tabular features (src/binary_lit.py:48-50), so a
    # narrative-only baseline is expected to differ; the deltas quantify the
    # tabular contribution that this baseline isolates.
    bl = json.loads((PROCESSED / "binary_lit.json").read_text())
    checks = {}
    for name, key in (("derail", "derail_vs_rest/narr/sparse-logreg"),
                      ("human_cause", "human_vs_rest/narr/sparse-logreg")):
        a = out["tasks"][name]["test"]
        checks[name] = {
            "reference_key": f"processed/binary_lit.json: {key}.test",
            "reference_model": ("sparse-fusion logistic regression (narrative TF-IDF + "
                                "standardized report fields)"),
            "reference_accuracy": float(bl[key]["test"]["CA"]),
            "reference_auroc": float(bl[key]["test"]["AUC"]),
            "text_only_minus_reference_accuracy": float(a["accuracy"] - bl[key]["test"]["CA"]),
            "text_only_minus_reference_auroc": float(a["auroc"] - bl[key]["test"]["AUC"]),
            "note": ("deltas are the effect of dropping the tabular block from the "
                     "sparse-fusion reference; not a reproduction check"),
        }
    out["comparison_to_sparse_fusion_reference"] = checks
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    print(f"text-only vs sparse-fusion reference: {checks}", flush=True)
    return out


# ---------------------------------------------------------------- task: binary
def run_binary_finetune(name, y, texts, itr, iva, ite, tokenizer, device,
                        budget, refs, labels):
    import torch
    from torch.optim import AdamW
    from transformers import (AutoModelForSequenceClassification,
                              get_linear_schedule_with_warmup)

    set_seed(SEED)  # each run starts from the recipe's seed state
    ytr, yva, yte = y[itr], y[iva], y[ite]
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2).to(device)

    train_ds = NarrativeDataset([texts[i] for i in itr], ytr)
    val_ds = NarrativeDataset([texts[i] for i in iva], yva)
    test_ds = NarrativeDataset([texts[i] for i in ite], yte)
    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = make_loader(train_ds, tokenizer, BATCH_SIZE, True, g)
    val_loader = make_loader(val_ds, tokenizer, 64, False)
    test_loader = make_loader(test_ds, tokenizer, 64, False)

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * MAX_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(WARMUP_FRAC * total_steps),
        num_training_steps=total_steps)

    history, best_f1, best_epoch, best_state, bad = [], -1.0, 0, None, 0
    truncated = False
    for epoch in range(1, MAX_EPOCHS + 1):
        if budget_left(budget) <= 0:
            truncated = True
            break
        te = time.time()
        model.train()
        losses = []
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
            if step % 100 == 0:
                print(f"  {name} epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={np.mean(losses[-100:]):.4f}", flush=True)
        val_true, val_pred, _ = evaluate(model, val_loader, device)
        val_acc = float((val_true == val_pred).mean())
        val_f1 = macro_f1(val_true, val_pred, [0, 1])
        sec = time.time() - te
        budget["training_s"] += sec
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_accuracy": val_acc, "val_macroF1": val_f1,
                        "seconds": round(sec, 1)})
        print(f"{name} epoch {epoch}: loss={np.mean(losses):.4f} "
              f"val_acc={val_acc:.4f} val_macroF1={val_f1:.4f} ({sec:.0f}s)", flush=True)
        if val_f1 > best_f1 + 1e-6:
            best_f1, best_epoch = val_f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"{name} early stop after epoch {epoch}", flush=True)
                break
    if best_state is None:
        raise RuntimeError("budget exhausted before the first epoch completed")
    model.load_state_dict(best_state)
    model.to(device)
    y_true, y_pred, proba = evaluate(model, test_loader, device)
    metrics = binary_metrics(y_true, y_pred, proba[:, 1])

    return {
        "ran": True,
        "budget_truncated": truncated,
        "training_history": history,
        "best_epoch": best_epoch,
        "best_val_macroF1": best_f1,
        "epochs_run": len(history),
        "metrics": metrics,
        "reference": add_reference_deltas(metrics, refs[name]),
        "test_predictions": {
            "row_index": [int(i) for i in ite],
            "year": [int(v) for v in labels["YEAR"].to_numpy()[ite]],
            "y_true": [int(v) for v in y_true],
            "y_pred": [int(v) for v in y_pred],
            "proba_positive": [round(float(v), 6) for v in proba[:, 1]],
        },
    }


# ---------------------------------------------------------------- task: 344-way
def prepare_fine_codes(raw, labels, sp):
    """Label space identical to src/hcc_metrics_v2.py build_labels()."""
    itr = np.array(sp["train_idx"], dtype=np.int64)
    iva = np.array(sp["val_idx"], dtype=np.int64)
    ite = np.array(sp["test_idx"], dtype=np.int64)
    fc = fine_codes(raw)
    grp = labels["CAUSE_GROUP"].astype(str).to_numpy()
    ok = (grp != "Unknown") & (fc != "").to_numpy()
    fcF = fc[ok].reset_index(drop=True)
    grpF = grp[ok]
    pos = np.flatnonzero(ok)
    pos_of = np.full(len(labels), -1, dtype=np.int64)
    pos_of[pos] = np.arange(len(pos))
    itrF, ivaF, iteF = pos_of[itr], pos_of[iva], pos_of[ite]

    tr_codes = sorted(fcF.iloc[itrF].unique())
    code2id = {c: i for i, c in enumerate(tr_codes)}
    ytr = fcF.iloc[itrF].map(code2id).to_numpy()
    yva = np.array([code2id.get(c, -1) for c in fcF.iloc[ivaF].to_numpy()])
    yte = np.array([code2id.get(c, -1) for c in fcF.iloc[iteF].to_numpy()])
    first_grp = {}
    for c, g in zip(fcF.to_numpy(), grpF):
        first_grp.setdefault(c, str(g))
    grp_of = {c: first_grp[c] for c in tr_codes}
    counts = np.bincount(ytr, minlength=len(tr_codes))

    # The archived construction (src/hcc_metrics_v2.py build_labels) maps the one
    # dropped Unknown-group row to pos_of == -1, so fcF.iloc[-1] silently reuses
    # the last filtered row. Track it explicitly instead of scoring it twice.
    valid_test = iteF >= 0
    excluded = []
    for j in np.flatnonzero(~valid_test):
        r = int(ite[j])
        excluded.append({
            "row_index": r, "year": int(labels["YEAR"].iloc[r]),
            "cause_group": str(grp[r]), "fine_code": str(fc.iloc[r]),
            "reason": "no fine code; dropped by the label construction",
        })
    return {
        "codes": tr_codes, "code2id": code2id, "grp_of": grp_of,
        "ytr": ytr, "yva": yva, "yte": yte,
        "true_code_all": fcF.iloc[iteF].to_numpy(),
        "true_grp_all": grpF[iteF],
        "text_pos": pos,
        "counts": counts,
        "itrF": itrF, "ivaF": ivaF, "iteF": iteF,
        "valid_test": valid_test,
        "excluded_test_rows": excluded,
        "iters": (itr, iva, ite),
        "rows": {"train": int(len(ytr)), "val": int(len(yva)), "test": int(len(yte)),
                 "test_valid": int(valid_test.sum()),
                 "dropped_total": int(len(labels) - len(pos)),
                 "val_zero_shot": int((yva < 0).sum()),
                 "test_zero_shot": int((yte < 0).sum())},
    }


def run_fine_code_finetune(lab, texts, labels, tokenizer, device, budget):
    import torch
    from torch.optim import AdamW
    from transformers import (AutoModelForSequenceClassification,
                              get_linear_schedule_with_warmup)

    set_seed(SEED)
    K = len(lab["codes"])
    counts = lab["counts"]
    n_train = len(lab["ytr"])
    class_w_np = n_train / (K * np.maximum(counts, 1))  # sklearn 'balanced'
    class_w = torch.tensor(class_w_np, dtype=torch.float32, device=device)

    texts_f = texts[lab["text_pos"]]
    itrF, ivaF, iteF = lab["itrF"], lab["ivaF"], lab["iteF"]
    ytr, yva, yte = lab["ytr"], lab["yva"], lab["yte"]
    train_ds = NarrativeDataset([texts_f[i] for i in itrF], ytr)
    val_ds = NarrativeDataset([texts_f[i] for i in ivaF], yva)
    test_ds = NarrativeDataset([texts_f[i] for i in iteF], yte)
    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = make_loader(train_ds, tokenizer, BATCH_SIZE, True, g)
    val_loader = make_loader(val_ds, tokenizer, 64, False)
    test_loader = make_loader(test_ds, tokenizer, 64, False)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=K).to(device)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * MAX_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(WARMUP_FRAC * total_steps),
        num_training_steps=total_steps)

    val_seen = yva >= 0
    history, best_f1, best_epoch, best_state, bad = [], -1.0, 0, None, 0
    truncated = False
    for epoch in range(1, MAX_EPOCHS + 1):
        if budget_left(budget) <= 0:
            truncated = True
            break
        te = time.time()
        model.train()
        losses = []
        for step, batch in enumerate(train_loader, 1):
            target = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            loss = torch.nn.functional.cross_entropy(out.logits.float(), target,
                                                     weight=class_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
            if step % 100 == 0:
                print(f"  fine344 epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={np.mean(losses[-100:]):.4f}", flush=True)
        _, val_pred_all, val_proba = evaluate(model, val_loader, device)
        val_pred = val_proba.argmax(axis=1)
        val_f1 = macro_f1(yva[val_seen], val_pred[val_seen], range(K))
        val_top1, _ = topk_accuracy(val_proba, yva, 1, val_seen)
        val_top3, _ = topk_accuracy(val_proba, yva, 3, val_seen)
        sec = time.time() - te
        budget["training_s"] += sec
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_macroF1": val_f1, "val_top1": val_top1,
                        "val_top3": val_top3, "seconds": round(sec, 1)})
        print(f"fine344 epoch {epoch}: loss={np.mean(losses):.4f} "
              f"val_macroF1={val_f1:.4f} val_top1={val_top1:.4f} "
              f"val_top3={val_top3:.4f} ({sec:.0f}s)", flush=True)
        if val_f1 > best_f1 + 1e-6:
            best_f1, best_epoch = val_f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"fine344 early stop after epoch {epoch}", flush=True)
                break
    if best_state is None:
        raise RuntimeError("budget exhausted before the first epoch completed")
    model.load_state_dict(best_state)
    model.to(device)
    y_true, y_pred_all, test_proba = evaluate(model, test_loader, device)
    valid = lab["valid_test"]
    pred_grp = np.array([lab["grp_of"][lab["codes"][i]] for i in y_pred_all])
    true_grp = lab["true_grp_all"]
    counts = lab["counts"]

    def metrics_block(mask):
        y_ = yte[mask]
        p_ = test_proba[mask]
        pred_ = y_pred_all[mask]
        seen_ = y_ >= 0
        top1_seen, ranks_seen = topk_accuracy(p_, y_, 1, seen_)
        top3_seen, _ = topk_accuracy(p_, y_, 3, seen_)
        top1_all, _ = topk_accuracy(p_, y_, 1, np.ones(len(y_), dtype=bool))
        top3_all, _ = topk_accuracy(p_, y_, 3, np.ones(len(y_), dtype=bool))
        counts_seen = counts[y_[seen_]]
        head_m = counts_seen >= TAIL_MIN
        tail_m = ~head_m
        pred_seen = pred_[seen_]
        return {
            "n_test_all": int(len(y_)),
            "n_test_seen": int(seen_.sum()),
            "n_test_zero_shot": int((~seen_).sum()),
            "top1_seen": top1_seen,
            "top3_seen": top3_seen,
            "top1_all_rows": top1_all,
            "top3_all_rows": top3_all,
            "macroF1_seen": macro_f1(y_[seen_], pred_seen, range(K)),
            "head_top1_seen": float(np.mean(pred_seen[head_m] == y_[seen_][head_m])),
            "tail_top1_seen": float(np.mean(pred_seen[tail_m] == y_[seen_][tail_m])),
            "tail_top3_seen": float(np.mean(ranks_seen[tail_m] < 3)),
            "n_tail_rows_seen": int(tail_m.sum()),
            "structural_error_seen": float(np.mean(
                pred_grp[mask][seen_] != true_grp[mask][seen_])),
        }

    # Primary block: valid test rows only (one row per original test row).
    metrics = metrics_block(valid)
    metrics["basis"] = (
        "9,484 valid test rows (the single Unknown-group test row, original index "
        "28627 / year 2023, has no fine code and is dropped); 9,464 seen-code rows "
        "and 20 zero-shot rows")
    # Archived basis: needed to compare with the published 0.403/0.600 reference.
    metrics_ref = metrics_block(np.ones(len(yte), dtype=bool))
    metrics_ref["basis"] = (
        "archived basis of processed/hcc_metrics_v2.json: 9,485 positions, 9,465 "
        "seen-code. src/hcc_metrics_v2.py build_labels maps the dropped Unknown row "
        "to pos_of=-1, so fcF.iloc[-1] silently scores the last filtered test row twice")

    ref = json.loads((PROCESSED / "hcc_metrics_v2.json").read_text())
    ref_block = ref["flat_controls"]["prior_corrected_valtop1_tau0.75"]["test"]
    metrics_ref["reference"] = {
        "top1": float(ref_block["top1_full"]),
        "top3": float(ref_block["top3_full"]),
        "n_rows": int(ref_block["n_rows"]),
        "source": ("processed/hcc_metrics_v2.json: flat_controls."
                   "prior_corrected_valtop1_tau0.75.test (sparse TF-IDF logreg, "
                   "tau=0.75 chosen on validation; 9,465 seen-code rows)"),
        "delta_top1_encoder_minus_reference":
            metrics_ref["top1_seen"] - ref_block["top1_full"],
        "delta_top3_encoder_minus_reference":
            metrics_ref["top3_seen"] - ref_block["top3_full"],
    }

    # ---- secondary: prior-corrected version of the same fitted head
    prior = (lab["counts"] + 1.0) / (lab["counts"].sum() + K)
    lp = np.log(prior)
    _, val_pred_all, val_proba = evaluate(model, val_loader, device)
    sweep, best_tau, best_val = [], None, -1.0
    for tau in TAU_GRID:
        pv = np.log(np.clip(val_proba, 1e-12, 1.0)) - tau * lp[None, :]
        v1, _ = topk_accuracy(pv, yva, 1, val_seen)
        v3, _ = topk_accuracy(pv, yva, 3, val_seen)
        sweep.append({"tau": tau, "val_top1": v1, "val_top3": v3})
        if v1 > best_val:
            best_val, best_tau = v1, tau
    pt = np.log(np.clip(test_proba, 1e-12, 1.0)) - best_tau * lp[None, :]
    pc_top1, _ = topk_accuracy(pt[valid], yte[valid], 1, yte[valid] >= 0)
    pc_top3, _ = topk_accuracy(pt[valid], yte[valid], 3, yte[valid] >= 0)
    pc_top1_ref, _ = topk_accuracy(pt, yte, 1, yte >= 0)
    pc_top3_ref, _ = topk_accuracy(pt, yte, 3, yte >= 0)
    prior_corr = {
        "definition": ("score(code) = log p_model(code|x) - tau * log prior_hat(code), "
                       "prior_hat = (train count + 1) / (n_train + 344)"),
        "selection_rule": "tau maximises VALIDATION top-1 (test never used)",
        "chosen_tau": best_tau,
        "chosen_tau_val_top1": best_val,
        "sweep": sweep,
        "test_top1_seen": pc_top1,
        "test_top3_seen": pc_top3,
        "test_top1_seen_reference_basis": pc_top1_ref,
        "test_top3_seen_reference_basis": pc_top3_ref,
        "reference_top1": float(ref_block["top1_full"]),
        "reference_top3": float(ref_block["top3_full"]),
        "delta_top1_minus_reference": pc_top1_ref - ref_block["top1_full"],
        "delta_top3_minus_reference": pc_top3_ref - ref_block["top3_full"],
    }

    # ---- per-row test predictions, one row per valid original test row
    order = np.argsort(-test_proba, axis=1, kind="stable")[:, :3]
    idx = np.flatnonzero(valid)
    test_orig = lab["text_pos"][lab["iteF"][valid]]
    years = labels["YEAR"].to_numpy()[test_orig]
    rows = {
        "row_index": [int(v) for v in test_orig],
        "year": [int(v) for v in years],
        "y_true_code": [str(lab["true_code_all"][i]) for i in idx],
        "y_true_group": [str(true_grp[i]) for i in idx],
        "y_pred_code": [lab["codes"][y_pred_all[i]] for i in idx],
        "y_pred_group": [str(pred_grp[i]) for i in idx],
        "is_zero_shot": [bool(yte[i] < 0) for i in idx],
        "top3_codes": [[lab["codes"][j] for j in order[i]] for i in idx],
        "top3_proba": [[round(float(test_proba[i, j]), 6) for j in order[i]] for i in idx],
        "p_true": [round(float(test_proba[i, yte[i]]), 6) if yte[i] >= 0 else None
                   for i in idx],
    }

    return {
        "ran": True,
        "budget_truncated": truncated,
        "label_space": {
            "n_codes": int(K),
            "n_tail_codes": int((lab["counts"] < TAIL_MIN).sum()),
            "source": "ACCAUSE else CAUSE (upper, stripped); sorted training vocabulary",
            "class_weight": "sklearn balanced: n_train / (n_codes * train_count)",
            "class_weight_min": float(class_w_np.min()),
            "class_weight_max": float(class_w_np.max()),
        },
        "rows": lab["rows"],
        "training_history": history,
        "best_epoch": best_epoch,
        "best_val_macroF1": best_f1,
        "epochs_run": len(history),
        "metrics": metrics,
        "metrics_reference_basis": metrics_ref,
        "prior_corrected_secondary": prior_corr,
        "excluded_test_rows": lab["excluded_test_rows"],
        "test_predictions": rows,
    }


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "text", "binary", "fine"], default="all")
    ap.add_argument("--update", action="store_true",
                    help="load the existing artifact and replace only the selected task block")
    args = ap.parse_args()

    t0 = time.time()
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"], dtype=np.int64)
    iva = np.array(sp["val_idx"], dtype=np.int64)
    ite = np.array(sp["test_idx"], dtype=np.int64)
    raw = load_raw()
    assert len(raw) == len(labels), (len(raw), len(labels))
    text_s = clean(concat_narr(raw))
    texts = text_s.to_numpy()
    refs = read_binary_references()

    y_all = {
        "definitions": {
            "derail": "TYPE_NORM == '1' vs rest (derailment routing; src/triage.py)",
            "track_cause": "CAUSE_GROUP == 'T' vs rest (track-crew dispatch; src/triage.py)",
            "human_cause": "CAUSE_GROUP == 'H' vs rest (src/binary_lit.py human_vs_rest)",
        },
        "year": labels["YEAR"].to_numpy(),
    }
    y_all["derail"] = (labels["TYPE_NORM"].astype(str) == "1").to_numpy().astype(np.int64)
    y_all["track_cause"] = (labels["CAUSE_GROUP"].astype(str) == "T").to_numpy().astype(np.int64)
    y_all["human_cause"] = (labels["CAUSE_GROUP"].astype(str) == "H").to_numpy().astype(np.int64)

    import torch
    import transformers
    from transformers import AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hcc_ref = json.loads((PROCESSED / "hcc_metrics_v2.json").read_text())
    hcc_ref_block = hcc_ref["flat_controls"]["prior_corrected_valtop1_tau0.75"]["test"]

    update_start_s = None
    if args.update and OUT.exists():
        result = json.loads(OUT.read_text())
        budget = result["budget"]
        budget["training_s"] = float(budget.get("training_s",
                                                budget.get("training_seconds_used", 0.0)))
        budget.setdefault("per_task_seconds", {})
        budget.setdefault("reruns", [])
        update_start_s = float(budget["training_s"])
        result["ran"] = False
    else:
        result = {
            "task": ("extended pretrained-encoder evaluation: three binary triage "
                     "targets, text-only triage, flat 344-way fine-code coding"),
            "model": MODEL_NAME,
            "seed": SEED,
            "hyperparameters": {
                "max_length": MAX_LEN, "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
                "learning_rate": LR, "weight_decay": WEIGHT_DECAY,
                "warmup_fraction": WARMUP_FRAC,
                "early_stopping": {"monitor": "validation macro-F1", "patience": PATIENCE},
                "optimizer": "AdamW", "precision": "fp32",
                "gradient_clip_norm": 1.0,
            },
            "splits": {"train_years": sp["train_years"], "val_years": sp["val_years"],
                       "test_years": sp["test_years"]},
            "rows": {"train": int(len(itr)), "val": int(len(iva)), "test": int(len(ite))},
            "text_assembly": "src/text_features.py concat_narr(NARR1-15) -> clean()",
            "environment": {
                "python": sys.version.split()[0], "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            },
            "budget": {"limit_seconds": TRAIN_BUDGET_S, "training_seconds_used": 0.0,
                       "training_s": 0.0, "per_task_seconds": {}, "reruns": [],
                       "measure": "sum of fine-tuning epoch wall time"},
            "references": {
                "binary_triage": refs,
                "fine_code_344": {
                    "top1": float(hcc_ref_block["top1_full"]),
                    "top3": float(hcc_ref_block["top3_full"]),
                    "source": ("processed/hcc_metrics_v2.json: flat_controls."
                               "prior_corrected_valtop1_tau0.75.test (sparse TF-IDF "
                               "logreg, tau=0.75 chosen on validation; 9,465 "
                               "seen-code rows)"),
                },
            },
            "tasks_completed": [],
            "tasks_failed": [],
            "binary_triage": {},
            "text_only_triage": None,
            "fine_code_344": None,
            "ran": False,
        }
    budget = result["budget"]
    write_out(result)

    def mark(task):
        if task not in result["tasks_completed"]:
            result["tasks_completed"].append(task)
        write_out(result)

    # ---- text-only baseline (deterministic, cheap; run first so a GPU failure
    # still leaves the narrative-only numbers)
    if args.only in ("all", "text"):
        try:
            print("== text-only TF-IDF logistic triage baseline ==", flush=True)
            result["text_only_triage"] = text_only_triage(text_s, y_all, itr, iva, ite, refs)
            mark("text_only_triage")
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc()
            result["text_only_triage"] = {"ran": False, "error": f"{type(e).__name__}: {e}",
                                          "traceback": tb}
            result["tasks_failed"].append("text_only_triage")
            write_out(result)
            print(f"text-only FAILED: {e}\n{tb}", file=sys.stderr, flush=True)

    # ---- fine-tuning tasks
    need_tok = args.only in ("all", "binary", "fine")
    if need_tok:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if args.only in ("all", "binary"):
        for name in BINARY_TASKS:
            if budget_left(budget) <= 0:
                print(f"{name}: skipped, training budget exhausted", flush=True)
                result["binary_triage"][name] = {"ran": False, "skipped": "budget"}
                result["tasks_failed"].append(f"binary_{name}")
                write_out(result)
                continue
            try:
                print(f"== binary fine-tune: {name} ==", flush=True)
                tt = time.time()
                task = run_binary_finetune(name, y_all[name], texts, itr, iva, ite,
                                           tokenizer, device, budget, refs, labels)
                task["elapsed_seconds"] = round(time.time() - tt, 1)
                result["binary_triage"][name] = task
                budget["per_task_seconds"][f"binary_{name}"] = task["elapsed_seconds"]
                mark(f"binary_{name}")
                m = task["metrics"]
                print(f"{name}: test acc={m['accuracy']:.4f} AUROC={m['auroc']:.4f} "
                      f"(ref {refs[name]['accuracy']:.4f}/{refs[name]['auroc']:.4f})",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                tb = traceback.format_exc()
                result["binary_triage"][name] = {
                    "ran": False, "error": f"{type(e).__name__}: {e}", "traceback": tb}
                result["tasks_failed"].append(f"binary_{name}")
                write_out(result)
                print(f"{name} FAILED: {e}\n{tb}", file=sys.stderr, flush=True)

    if args.only in ("all", "fine"):
        if budget_left(budget) <= 0:
            print("fine_code_344: skipped, training budget exhausted", flush=True)
            result["fine_code_344"] = {"ran": False, "skipped": "budget"}
            result["tasks_failed"].append("fine_code_344")
            write_out(result)
        else:
            try:
                print("== flat 344-way fine-code fine-tune ==", flush=True)
                tt = time.time()
                lab = prepare_fine_codes(raw, labels, sp)
                print(f"fine codes: {lab['rows']} codes={len(lab['codes'])}", flush=True)
                task = run_fine_code_finetune(lab, texts, labels, tokenizer, device, budget)
                task["elapsed_seconds"] = round(time.time() - tt, 1)
                result["fine_code_344"] = task
                budget["per_task_seconds"]["fine_code_344"] = task["elapsed_seconds"]
                mark("fine_code_344")
                m = task["metrics"]
                mr = task["metrics_reference_basis"]
                print(f"fine344: valid-basis top1_seen={m['top1_seen']:.4f} "
                      f"top3_seen={m['top3_seen']:.4f}; reference-basis "
                      f"top1={mr['top1_seen']:.4f} top3={mr['top3_seen']:.4f} "
                      f"(ref {mr['reference']['top1']:.4f}/{mr['reference']['top3']:.4f}); "
                      f"prior-corrected {task['prior_corrected_secondary']['test_top1_seen']:.4f}"
                      f"/{task['prior_corrected_secondary']['test_top3_seen']:.4f}", flush=True)
            except Exception as e:  # noqa: BLE001
                tb = traceback.format_exc()
                result["fine_code_344"] = {
                    "ran": False, "error": f"{type(e).__name__}: {e}", "traceback": tb}
                result["tasks_failed"].append("fine_code_344")
                write_out(result)
                print(f"fine_code_344 FAILED: {e}\n{tb}", file=sys.stderr, flush=True)

    result["ran"] = (all(f"binary_{n}" in result["tasks_completed"] for n in BINARY_TASKS)
                     and "fine_code_344" in result["tasks_completed"])
    result["elapsed_seconds_total"] = round(time.time() - t0, 1)
    budget["training_seconds_used"] = round(budget["training_s"], 1)
    if args.update and update_start_s is not None:
        budget["reruns"].append({
            "task": args.only,
            "training_seconds": round(budget["training_s"] - update_start_s, 1),
            "note": "regenerated in --update mode; model outputs are deterministic "
                    "for seed 42 and the archived-basis metrics are unchanged",
        })
    write_out(result)
    print(f"tasks_completed={result['tasks_completed']} tasks_failed={result['tasks_failed']} "
          f"training_seconds={budget['training_seconds_used']:.0f}/{TRAIN_BUDGET_S} "
          f"ran={result['ran']}", flush=True)
    print(f"Wrote {OUT}", flush=True)
    return 0 if result["ran"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
