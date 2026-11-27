"""Optional classifier: TF-IDF + logistic regression for the binary potentially-unfair label.

Protocol:
  * Separate contract-disjoint 30/10/10 train/dev/test split (CLF_SPLIT_SEED).
  * Exact normalized duplicates are collapsed within each partition; sentences of
    dev/test that also appear in an earlier partition (train, then dev) are purged.
  * Word 1-2 gram TF-IDF fitted on training contracts only.
  * Regularization C and the decision threshold are chosen on dev (PR-AUC, then F1).
  * Test is scored once with the frozen model; always-negative baseline reported.

Usage:
    python scripts/train_classifier.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score,
)
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.models import ARTIFACTS_DIR, load_corpus  # noqa: E402

CLF_SPLIT_SEED = 7  # independent of the retrieval split; fixed before training
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]


def split_contracts(contracts: list[str]) -> dict[str, set[str]]:
    perm = np.random.default_rng(CLF_SPLIT_SEED).permutation(sorted(contracts)).tolist()
    return {"train": set(perm[:30]), "dev": set(perm[30:40]), "test": set(perm[40:])}


def partition_data(groups, split) -> tuple[dict[str, tuple[list[str], np.ndarray]], dict[str, int]]:
    """Per partition: unique normalized sentences (training text = corpus normalization),
    labelled unfair if any occurrence in that partition is unfair."""
    parts: dict[str, dict[str, bool]] = {p: {} for p in split}
    for g in groups:
        for o in g.occurrences:
            for p, contracts in split.items():
                if o.contract in contracts:
                    parts[p][g.text] = parts[p].get(g.text, False) or o.unfair
    seen = set(parts["train"])
    purged = {}
    for p in ["dev", "test"]:
        overlap = seen & parts[p].keys()
        purged[p] = len(overlap)
        for t in overlap:
            del parts[p][t]
        seen |= parts[p].keys()
    print(f"purged cross-partition duplicates: {purged}")
    return {p: (list(d), np.array(list(d.values()), dtype=int)) for p, d in parts.items()}, purged


def make_pipeline(c: float) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
        ("lr", LogisticRegression(C=c, class_weight="balanced", max_iter=5000)),
    ])


def metrics(y: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, prob)),
        "accuracy": float((pred == y).mean()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main() -> None:
    groups = load_corpus()
    contracts = sorted({o.contract for g in groups for o in g.occurrences})
    split = split_contracts(contracts)
    data, purged = partition_data(groups, split)
    for p, (x, y) in data.items():
        print(f"{p:5s}: {len(split[p])} contracts, {len(x)} sentences, {y.sum()} unfair ({y.mean():.1%})")

    (x_tr, y_tr), (x_dev, y_dev), (x_te, y_te) = data["train"], data["dev"], data["test"]

    # 1) choose C on dev PR-AUC (threshold-free)
    grid = {}
    for c in C_GRID:
        grid[c] = float(average_precision_score(y_dev, make_pipeline(c).fit(x_tr, y_tr).predict_proba(x_dev)[:, 1]))
        print(f"C={c:<6} dev PR-AUC={grid[c]:.4f}")
    best_c = max(C_GRID, key=lambda c: (grid[c], -c))
    model = make_pipeline(best_c).fit(x_tr, y_tr)

    # 2) choose threshold on dev maximizing F1
    dev_prob = model.predict_proba(x_dev)[:, 1]
    prec, rec, thr = precision_recall_curve(y_dev, dev_prob)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    threshold = float(thr[int(np.argmax(f1))])
    print(f"selected C={best_c}, threshold={threshold:.3f}")

    # 3) score test once
    test_prob = model.predict_proba(x_te)[:, 1]
    result = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split_seed": CLF_SPLIT_SEED,
        "split": {p: sorted(v) for p, v in split.items()},
        "sizes": {p: {"n": len(x), "unfair": int(y.sum())} for p, (x, y) in data.items()},
        "purged_duplicates": purged,
        "c_grid_dev_pr_auc": {str(k): v for k, v in grid.items()},
        "selected_c": best_c,
        "threshold": threshold,
        "dev": metrics(y_dev, dev_prob, threshold),
        "dev_at_0.5": metrics(y_dev, dev_prob, 0.5),
        "test": metrics(y_te, test_prob, threshold),
        "test_at_0.5": metrics(y_te, test_prob, 0.5),
        "test_always_negative": metrics(y_te, np.zeros(len(y_te)), 0.5),
    }
    result["test_always_negative"]["pr_auc"] = float(y_te.mean())  # chance level = prevalence

    vocab = model.named_steps["tfidf"].get_feature_names_out()
    coefs = model.named_steps["lr"].coef_[0]
    result["top_unfair_features"] = [vocab[i] for i in np.argsort(coefs)[-20:][::-1]]
    result["top_fair_features"] = [vocab[i] for i in np.argsort(coefs)[:20]]

    for name in ["test", "test_at_0.5", "test_always_negative"]:
        m = result[name]
        print(f"{name:22s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
              f"PR-AUC={m['pr_auc']:.3f} acc={m['accuracy']:.3f} {m['confusion_matrix']}")

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "classifier.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    joblib.dump({"pipeline": model, "threshold": threshold, "selected_c": best_c,
                 "preprocessing": "app.data.normalize"}, ARTIFACTS_DIR / "classifier.joblib")


if __name__ == "__main__":
    main()
