"""Held-out evaluation on the official AG News test set.

Computes accuracy, per-class precision/recall/F1, macro and weighted
averages, and a confusion matrix. Writes:
    <output-dir>/evaluation.json
    <output-dir>/confusion_matrix.png

The test set is the official AG News test split, which is never used for
training or validation, so these numbers are a clean held-out estimate.

Usage:
    python -m src.evaluate --adapter-dir outputs/llama32-1b-agnews-lora
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.config import DEFAULT_BASE_MODEL, DEFAULT_SEED, LABELS
from src.data_prep import load_ag_news_splits
from src.inference import TextClassifier


def predict_all(classifier: TextClassifier, texts: list[str], batch_size: int = 64):
    """Predict labels for all texts; returns (pred_ids, prob_matrix)."""
    pred_ids: list[int] = []
    prob_rows: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        for result in classifier.predict_batch(chunk):
            pred_ids.append(result["label_id"])
            prob_rows.append([result["probabilities"][label] for label in LABELS])
    return np.array(pred_ids), np.array(prob_rows)


def compute_evaluation(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Accuracy + per-class P/R/F1 + confusion matrix as a JSON-ready dict."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
    return {
        "num_examples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in LABELS
        },
        "macro_avg": {
            "precision": float(report["macro avg"]["precision"]),
            "recall": float(report["macro avg"]["recall"]),
            "f1": float(report["macro avg"]["f1-score"]),
        },
        "weighted_avg": {
            "precision": float(report["weighted avg"]["precision"]),
            "recall": float(report["weighted avg"]["recall"]),
            "f1": float(report["weighted avg"]["f1-score"]),
        },
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": cm.astype(int).tolist(),
            "note": "rows = true label, columns = predicted label",
        },
    }


def save_confusion_matrix_png(evaluation: dict, path: str) -> None:
    cm = np.array(evaluation["confusion_matrix"]["matrix"], dtype=float)
    # Row-normalize for the heatmap annotations (recall per true class).
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), labels=LABELS, rotation=30, ha="left")
    ax.set_yticks(range(len(LABELS)), labels=LABELS)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(
        f"AG News held-out test — accuracy {evaluation['accuracy']:.3f} "
        f"(n={evaluation['num_examples']})"
    )
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}\n({cm_norm[i, j]:.1%})",
                ha="center",
                va="center",
                color="white" if cm_norm[i, j] > 0.5 else "black",
                fontsize=9,
            )
    fig.colorbar(image, ax=ax, label="Row fraction")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_evaluation(
    base_model: str,
    adapter_dir: str | None,
    output_dir: str = "results",
    max_test_samples: int | None = None,
    batch_size: int = 64,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Load the model, evaluate on the held-out test set, write artifacts."""
    splits = load_ag_news_splits(seed=seed, max_test_samples=max_test_samples)
    test = splits["test"]
    texts = test["text"]
    y_true = np.array(test["label"], dtype=int)

    classifier = TextClassifier(base_model=base_model, adapter_dir=adapter_dir)
    y_pred, _probs = predict_all(classifier, texts, batch_size=batch_size)

    evaluation = compute_evaluation(y_true, y_pred)
    evaluation["base_model"] = base_model
    evaluation["adapter_dir"] = adapter_dir
    evaluation["test_set"] = "AG News official test split (held out)"

    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "evaluation.json")
    png_path = os.path.join(output_dir, "confusion_matrix.png")
    with open(json_path, "w") as f:
        json.dump(evaluation, f, indent=2)
    save_confusion_matrix_png(evaluation, png_path)

    print(f"Held-out test accuracy: {evaluation['accuracy']:.4f} "
          f"(n={evaluation['num_examples']})")
    print(f"Macro F1: {evaluation['macro_avg']['f1']:.4f}")
    for label in LABELS:
        pc = evaluation["per_class"][label]
        print(
            f"  {label:9s} P={pc['precision']:.3f} R={pc['recall']:.3f} "
            f"F1={pc['f1']:.3f} support={pc['support']}"
        )
    print(f"Wrote {json_path} and {png_path}")
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate on the AG News test set.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-dir", default="outputs/llama32-1b-agnews-lora")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    run_evaluation(
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        max_test_samples=args.max_test_samples,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
