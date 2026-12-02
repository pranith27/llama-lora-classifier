"""CPU smoke test: runs the full pipeline end to end with a tiny model.

    data prep -> LoRA training (a few steps) -> held-out evaluation
    -> single-text inference

It uses the public tiny checkpoint `hf-internal-testing/tiny-random-
LlamaForCausalLM` and small AG News subsets, so it finishes in about a
minute on CPU with no GPU and no Hugging Face token.

IMPORTANT: the tiny model is randomly initialized. Its accuracy will be
near chance (~25% for 4 classes). Every number printed here exists only to
prove the code paths work — it is NOT the project's accuracy. The real
results come from the full Llama 3.2 run documented in the README.

Run:
    python scripts/smoke_test.py
    # or
    python -m src.train --smoke-test
"""

from __future__ import annotations

import os

from src.config import LABELS, TINY_MODEL, TrainConfig
from src.data_prep import prepare_datasets
from src.evaluate import run_evaluation
from src.inference import TextClassifier
from src.model_utils import load_tokenizer
from src.train import train

SMOKE_DIR = os.path.join("outputs", "smoke-test")

BANNER = "=" * 72


def _check(condition: bool, message: str) -> None:
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {message}")
    if not condition:
        raise AssertionError(message)


def run_smoke_test() -> dict:
    print(BANNER)
    print("SMOKE TEST ONLY — tiny random model on CPU.")
    print("Metrics below prove the code paths run; they are NOT project results.")
    print(BANNER)

    # ---- 1. Data prep -------------------------------------------------
    print("\n[1/4] Data preparation (AG News subsets)")
    tokenizer = load_tokenizer(TINY_MODEL)
    tokenized, _raw, stats = prepare_datasets(
        tokenizer,
        max_length=64,
        max_train_samples=256,
        max_val_samples=64,
        max_test_samples=64,
    )
    print(f"  split sizes: {stats['split_sizes']}")
    for name, dist in stats["label_distribution"].items():
        present = [label for label, v in dist.items() if v["count"] > 0]
        _check(
            set(present) == set(LABELS),
            f"{name} split contains all 4 labels",
        )
    sample = tokenized["train"][0]
    _check(
        {"input_ids", "attention_mask", "labels"} <= set(sample.keys()),
        "tokenized example has input_ids / attention_mask / labels",
    )
    _check(0 <= sample["labels"] < len(LABELS), "label id is in range")

    # ---- 2. Training (a few LoRA steps) -------------------------------
    print("\n[2/4] LoRA training (tiny model, 12 steps)")
    cfg = TrainConfig(
        base_model=TINY_MODEL,
        output_dir=SMOKE_DIR,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        learning_rate=5e-4,
        train_batch_size=8,
        eval_batch_size=16,
        max_length=64,
        max_train_samples=256,
        max_val_samples=64,
        max_test_samples=64,
        max_steps=12,
    )
    metrics = train(cfg)
    _check(
        os.path.isfile(os.path.join(SMOKE_DIR, "adapter_config.json")),
        "LoRA adapter was saved",
    )
    _check(
        os.path.isfile(os.path.join(SMOKE_DIR, "train_metrics.json")),
        "train_metrics.json was saved",
    )
    print(
        f"  trainable fraction (tiny model): "
        f"{metrics['parameters']['trainable_fraction']:.2%}"
    )

    # ---- 3. Held-out evaluation ---------------------------------------
    print("\n[3/4] Held-out evaluation (test subset, smoke numbers only)")
    evaluation = run_evaluation(
        base_model=TINY_MODEL,
        adapter_dir=SMOKE_DIR,
        output_dir=os.path.join(SMOKE_DIR, "evaluation"),
        max_test_samples=64,
        batch_size=16,
    )
    _check(
        os.path.isfile(os.path.join(SMOKE_DIR, "evaluation", "evaluation.json")),
        "evaluation.json was written",
    )
    _check(
        os.path.isfile(os.path.join(SMOKE_DIR, "evaluation", "confusion_matrix.png")),
        "confusion_matrix.png was written",
    )
    print(
        f"  smoke-test accuracy: {evaluation['accuracy']:.3f} "
        f"(expected near chance 0.25 — tiny random model)"
    )

    # ---- 4. Inference --------------------------------------------------
    print("\n[4/4] Inference (single texts)")
    classifier = TextClassifier(base_model=TINY_MODEL, adapter_dir=SMOKE_DIR)
    examples = [
        "The home team scored a late goal to win the championship final.",
        "Stocks climbed after the central bank held interest rates steady.",
    ]
    for text in examples:
        result = classifier.predict(text)
        probs = result["probabilities"]
        total = sum(probs.values())
        print(f"  text: {text[:60]}...")
        print(f"    -> {result['label']}  probs="
              + ", ".join(f"{k}={v:.3f}" for k, v in probs.items()))
        _check(result["label"] in LABELS, "predicted label is in the label set")
        _check(abs(total - 1.0) < 1e-4, f"probabilities sum to ~1 (got {total:.6f})")
        _check(
            result["label"] == max(probs, key=probs.get),
            "predicted label is the argmax of the probabilities",
        )

    print("\n" + BANNER)
    print("SMOKE TEST PASSED — data prep, LoRA training, evaluation, and")
    print("inference code paths all work end to end on CPU.")
    print("Reminder: smoke metrics are meaningless (tiny random model).")
    print("Full results require the Llama 3.2 run — see README.md.")
    print(BANNER)
    return {"metrics": metrics, "evaluation": evaluation}


if __name__ == "__main__":
    run_smoke_test()
