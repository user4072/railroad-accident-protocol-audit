"""Pretrained-encoder baseline for five-way cause-group coding (diagnosis track).

Fine-tunes distilbert-base-uncased on the project's narrative assembly
(src/text_features.py: concat_narr -> clean) and temporal splits
(train 2012-2018, val 2019-2020, test 2021-2024), target = first character of
ACCAUSE mapped to {E,H,M,S,T} with Unknown rows dropped (labels.csv).

Protocol (pre-registered): max_len 128, batch 32, max 3 epochs, lr 2e-5,
early stopping on validation macro-F1, seed 42. Test metrics on 2021-2024.
Paired bootstrap (2000 resamples) of the test macro-F1 difference against the
deterministic sparse TF-IDF logistic reference; that reference's headline
metrics are read from processed/diagnostics.json and its per-row predictions
are regenerated from the saved train-fit vectorizer (same deterministic model).

Writes processed/transformer_baseline.json. Run:
  python src/transformer_baseline.py
"""
import json
import random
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

MODEL_NAME = "distilbert-base-uncased"
CLASSES = ["E", "H", "M", "S", "T"]
MAX_LEN = 128
BATCH_SIZE = 32
MAX_EPOCHS = 3
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_FRAC = 0.10
PATIENCE = 1
SEED = 42
N_BOOT = 2000
BOOT_SEED = 42
OUT = PROCESSED / "transformer_baseline.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def encode(y: np.ndarray) -> np.ndarray:
    cmap = {c: i for i, c in enumerate(CLASSES)}
    return np.array([cmap[v] for v in y], dtype=np.int64)


def macro_f1_sklearn(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro", labels=list(range(len(CLASSES))),
                          zero_division=0))


def macro_f1_conf(y_true: np.ndarray, y_pred: np.ndarray, k: int = 5) -> float:
    """Macro-F1 over a fixed k-class space from one bincount (bootstrap fast path)."""
    cm = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    sup = cm.sum(axis=1).astype(float)
    prd = cm.sum(axis=0).astype(float)
    denom = 2 * tp + (prd - tp) + (sup - tp)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1.0), 0.0)
    return float(f1.mean())


class NarrativeDataset:
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return {"text": self.texts[i], "label": int(self.labels[i])}


def make_loader(dataset, tokenizer, batch_size, shuffle, generator=None):
    import torch
    from torch.utils.data import DataLoader

    def collate(batch):
        enc = tokenizer([b["text"] for b in batch], truncation=True, max_length=MAX_LEN,
                        padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      num_workers=0, generator=generator)


def evaluate(model, loader, device):
    import torch
    model.eval()
    logits_all, y_all = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits.float()
            logits_all.append(logits.cpu())
            y_all.append(labels)
    logits = torch.cat(logits_all).numpy()
    y_true = torch.cat(y_all).numpy()
    proba = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    y_pred = proba.argmax(axis=1)
    return y_true, y_pred, proba


def sparse_reference(text, labels, itr, ite, yc):
    """Regenerate the deterministic sparse TF-IDF logistic reference and reconcile
    its headline metrics with the project artifact processed/diagnostics.json."""
    from sklearn.linear_model import LogisticRegression
    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    X = vec.transform(text)
    ytr = encode(yc[itr])
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(X[itr], ytr)
    pred = model.predict(X[ite])
    acc = float((pred == encode(yc[ite])).mean())
    mf1 = macro_f1_sklearn(encode(yc[ite]), pred)
    artifact = json.loads((PROCESSED / "diagnostics.json").read_text())[
        "cause_sparse_logreg_overall_test"]
    return {
        "source": "processed/diagnostics.json:cause_sparse_logreg_overall_test",
        "artifact": {"accuracy": artifact["acc"], "macroF1": artifact["macroF1"],
                     "protocol": artifact.get("protocol")},
        "regenerated": {"accuracy": acc, "macroF1": mf1,
                        "protocol": "TF-IDF(1,2)-logreg C=1.0, train 2012-18, "
                                    "test 2021-24, Unknown excluded"},
        "matches_artifact_4dp": bool(round(acc, 4) == artifact["acc"]
                                     and round(mf1, 4) == artifact["macroF1"]),
        "pred": pred,
        "acc": acc,
        "macroF1": mf1,
    }


def main() -> int:
    t0 = time.time()
    set_seed(SEED)
    import torch
    from torch.optim import AdamW
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__}", flush=True)

    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr_all = np.array(sp["train_idx"], dtype=np.int64)
    iva_all = np.array(sp["val_idx"], dtype=np.int64)
    ite_all = np.array(sp["test_idx"], dtype=np.int64)
    raw = load_raw()
    assert len(raw) == len(labels), (len(raw), len(labels))
    text_s = clean(concat_narr(raw))
    texts = text_s.to_numpy()
    yc = labels["CAUSE_GROUP"].astype(str).to_numpy()

    # Drop Unknown-group rows per the manuscript (one test row; none in train/val).
    itr = itr_all[yc[itr_all] != "Unknown"]
    iva = iva_all[yc[iva_all] != "Unknown"]
    ite = ite_all[yc[ite_all] != "Unknown"]
    n_dropped = {"train": int(len(itr_all) - len(itr)),
                 "val": int(len(iva_all) - len(iva)),
                 "test": int(len(ite_all) - len(ite))}
    print(f"rows train={len(itr)} val={len(iva)} test={len(ite)} "
          f"dropped={n_dropped}", flush=True)
    assert set(np.unique(yc[itr])) == set(CLASSES)
    assert set(np.unique(yc[iva])) == set(CLASSES)
    assert set(np.unique(yc[ite])) <= set(CLASSES)

    # Sparse reference is deterministic and fast; compute it before the GPU run
    # so a model-download/training failure still leaves its reconciled numbers.
    sparse = sparse_reference(text_s, labels, itr, ite, yc)
    print(f"sparse test acc={sparse['acc']:.4f} macroF1={sparse['macroF1']:.4f} "
          f"artifact match={sparse['matches_artifact_4dp']}", flush=True)

    base = {
        "task": "five-way cause-group coding (first char of ACCAUSE -> E/H/M/S/T)",
        "model": MODEL_NAME,
        "seed": SEED,
        "hyperparameters": {
            "max_length": MAX_LEN, "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
            "learning_rate": LR, "weight_decay": WEIGHT_DECAY,
            "warmup_fraction": WARMUP_FRAC,
            "early_stopping": {"monitor": "validation macro-F1", "patience": PATIENCE},
            "optimizer": "AdamW", "precision": "fp32",
        },
        "splits": {"train_years": sp["train_years"], "val_years": sp["val_years"],
                   "test_years": sp["test_years"]},
        "rows": {"train": int(len(itr)), "val": int(len(iva)), "test": int(len(ite)),
                 "unknown_dropped": n_dropped},
        "text_assembly": "src/text_features.py concat_narr(NARR1-15) -> clean()",
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "transformers": __import__("transformers").__version__,
                        "cuda": torch.cuda.is_available(),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
    }
    base["sparse_reference"] = {
        k: v for k, v in sparse.items() if k not in ("pred", "acc", "macroF1")
    }
    base["sparse_reference"]["test_predictions"] = [CLASSES[i] for i in sparse["pred"]]

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=len(CLASSES))
        model.to(device)

        train_ds = NarrativeDataset([texts[i] for i in itr], encode(yc[itr]))
        val_ds = NarrativeDataset([texts[i] for i in iva], encode(yc[iva]))
        test_ds = NarrativeDataset([texts[i] for i in ite], encode(yc[ite]))
        g = torch.Generator()
        g.manual_seed(SEED)
        train_loader = make_loader(train_ds, tokenizer, BATCH_SIZE, True, g)
        val_loader = make_loader(val_ds, tokenizer, 64, False)
        test_loader = make_loader(test_ds, tokenizer, 64, False)
        print(f"batches train={len(train_loader)} val={len(val_loader)} "
              f"test={len(test_loader)}", flush=True)

        optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        total_steps = len(train_loader) * MAX_EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(WARMUP_FRAC * total_steps),
            num_training_steps=total_steps)

        history = []
        best_f1, best_epoch, best_state, bad = -1.0, 0, None, 0
        for epoch in range(1, MAX_EPOCHS + 1):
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
                    print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                          f"loss={np.mean(losses[-100:]):.4f}", flush=True)
            val_true, val_pred, _ = evaluate(model, val_loader, device)
            val_acc = float((val_true == val_pred).mean())
            val_f1 = macro_f1_sklearn(val_true, val_pred)
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                            "val_accuracy": val_acc, "val_macroF1": val_f1,
                            "seconds": round(time.time() - te, 1)})
            print(f"epoch {epoch}: loss={np.mean(losses):.4f} "
                  f"val_acc={val_acc:.4f} val_macroF1={val_f1:.4f} "
                  f"({time.time() - te:.0f}s)", flush=True)
            if val_f1 > best_f1 + 1e-6:
                best_f1, best_epoch = val_f1, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    print(f"early stop after epoch {epoch} (no val macro-F1 gain)", flush=True)
                    break

        model.load_state_dict(best_state)
        model.to(device)
        y_true, y_pred, proba = evaluate(model, test_loader, device)
        acc = float((y_true == y_pred).mean())
        mf1 = macro_f1_sklearn(y_true, y_pred)

        # fast-path check on the full test sample
        assert abs(macro_f1_conf(y_true, y_pred) - mf1) < 1e-12, "confusion F1 mismatch"

        # Paired bootstrap over test rows: one resampled index set scores both models.
        n = len(y_true)
        rng = np.random.default_rng(BOOT_SEED)
        diffs = np.empty(N_BOOT)
        for b in range(N_BOOT):
            idx = rng.integers(0, n, n)
            diffs[b] = macro_f1_conf(y_true[idx], y_pred[idx]) - \
                macro_f1_conf(y_true[idx], sparse["pred"][idx])
        lo, hi = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
        diff = float(mf1 - sparse["macroF1"])

        from sklearn.metrics import confusion_matrix, f1_score
        per_class = f1_score(y_true, y_pred, average=None, labels=list(range(len(CLASSES))),
                             zero_division=0)
        row_year = labels["YEAR"].to_numpy()[ite]
        row_index = ite.tolist()

        result = dict(base)
        result.update({
            "ran": True,
            "training_history": history,
            "best_epoch": best_epoch,
            "best_val_macroF1": best_f1,
            "epochs_run": len(history),
            "elapsed_seconds": round(time.time() - t0, 1),
            "metrics": {
                "n_test": int(n),
                "accuracy": acc,
                "macroF1": mf1,
                "per_class_f1": {c: float(f) for c, f in zip(CLASSES, per_class)},
                "confusion_matrix": {
                    "labels": CLASSES,
                    "matrix": confusion_matrix(y_true, y_pred,
                                               labels=list(range(len(CLASSES)))).tolist(),
                },
            },
            "test_predictions": {
                "row_index": row_index,
                "year": [int(v) for v in row_year],
                "y_true": [CLASSES[i] for i in y_true],
                "y_pred": [CLASSES[i] for i in y_pred],
                "proba": {c: [round(float(v), 6) for v in proba[:, j]]
                          for j, c in enumerate(CLASSES)},
            },
            "paired_bootstrap": {
                "n_resamples": N_BOOT,
                "seed": BOOT_SEED,
                "metric": "macroF1",
                "observed_diff": diff,
                "ci95": [lo, hi],
                "boot_mean": float(diffs.mean()),
                "beats_sparse": bool(diff > 0 and lo > 0),
                "rule": "macro-F1 difference > 0 AND interval lower bound > 0",
            },
        })
        OUT.write_text(json.dumps(result, indent=2))
        print(f"test: acc={acc:.4f} macroF1={mf1:.4f} sparse={sparse['macroF1']:.4f} "
              f"diff={diff:+.4f} CI95=[{lo:+.4f},{hi:+.4f}] "
              f"beatsSparse={result['paired_bootstrap']['beats_sparse']}", flush=True)
        print(f"Wrote {OUT}", flush=True)
        return 0
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        result = dict(base)
        result.update({"ran": False, "error": f"{type(e).__name__}: {e}",
                       "traceback": tb, "elapsed_seconds": round(time.time() - t0, 1)})
        OUT.write_text(json.dumps(result, indent=2))
        print(f"FAILED: {type(e).__name__}: {e}\n{tb}", file=sys.stderr, flush=True)
        print(f"Wrote {OUT} with ran=false", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
