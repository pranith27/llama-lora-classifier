"""Data preparation for AG News topic classification.

Pipeline:
  1. Load AG News (120k train / 7.6k test) from the Hugging Face Hub.
  2. Split the official train set into train/validation (stratified, seeded).
     The official test set is kept untouched as the held-out test set.
  3. Tokenize with truncation; rename `label` -> `labels` for the Trainer.
  4. Compute dataset statistics (split sizes, label balance, token lengths).

Run standalone to inspect the data and write stats:
    python -m src.data_prep --tokenizer meta-llama/Llama-3.2-1B \
        --output-dir data/processed
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import numpy as np
from datasets import Dataset, load_dataset

from src.config import DATASET_NAME, DEFAULT_MAX_LENGTH, DEFAULT_SEED, LABELS
from src.model_utils import load_tokenizer


def _cap_balanced(dataset: Dataset, max_samples: int, seed: int) -> Dataset:
    """Take a label-balanced subset of at most `max_samples` rows.

    Used for smoke tests / quick experiments so small subsets still contain
    every class.
    """
    if max_samples is None or len(dataset) <= max_samples:
        return dataset
    per_label = max(1, max_samples // len(LABELS))
    indices_by_label: dict[int, list[int]] = {i: [] for i in range(len(LABELS))}
    for idx, label in enumerate(dataset["label"]):
        indices_by_label[int(label)].append(idx)
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for label in range(len(LABELS)):
        pool = indices_by_label[label]
        rng.shuffle(pool)
        chosen.extend(pool[:per_label])
    rng.shuffle(chosen)
    return dataset.select(chosen)


def load_ag_news_splits(
    val_fraction: float = 0.1,
    seed: int = DEFAULT_SEED,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
) -> dict[str, Dataset]:
    """Load AG News and return raw {'train', 'validation', 'test'} splits."""
    raw = load_dataset(DATASET_NAME)
    split = raw["train"].train_test_split(
        test_size=val_fraction,
        seed=seed,
        stratify_by_column="label",
    )
    splits = {
        "train": split["train"],
        "validation": split["test"],
        "test": raw["test"],
    }
    splits["train"] = _cap_balanced(splits["train"], max_train_samples, seed)
    splits["validation"] = _cap_balanced(splits["validation"], max_val_samples, seed)
    splits["test"] = _cap_balanced(splits["test"], max_test_samples, seed)
    return splits


def tokenize_splits(
    splits: dict[str, Dataset], tokenizer, max_length: int = DEFAULT_MAX_LENGTH
) -> dict[str, Dataset]:
    """Tokenize every split; output columns: input_ids, attention_mask, labels."""

    def _tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    tokenized = {}
    for name, ds in splits.items():
        tok = ds.map(
            _tokenize,
            batched=True,
            remove_columns=[c for c in ds.column_names if c != "label"],
            desc=f"Tokenizing {name}",
        )
        tokenized[name] = tok.rename_column("label", "labels")
    return tokenized


def _label_distribution(dataset: Dataset) -> dict[str, dict]:
    counts = Counter(int(x) for x in dataset["label"])
    total = len(dataset)
    return {
        LABELS[i]: {"count": counts.get(i, 0), "fraction": counts.get(i, 0) / total}
        for i in range(len(LABELS))
    }


def _token_length_stats(texts: list[str], tokenizer, max_length: int) -> dict:
    lengths = np.array(
        [len(ids) for ids in tokenizer(texts)["input_ids"]], dtype=np.int64
    )
    return {
        "sample_size": int(len(texts)),
        "mean": float(lengths.mean()),
        "p50": float(np.percentile(lengths, 50)),
        "p95": float(np.percentile(lengths, 95)),
        "max": int(lengths.max()),
        "max_length_setting": max_length,
        "fraction_truncated_at_max_length": float((lengths > max_length).mean()),
    }


def compute_stats(
    splits: dict[str, Dataset], tokenizer, max_length: int = DEFAULT_MAX_LENGTH
) -> dict:
    """Dataset statistics saved alongside every run for reproducibility."""
    sample_texts = splits["train"]["text"][:2000]
    return {
        "dataset": DATASET_NAME,
        "labels": LABELS,
        "split_sizes": {name: len(ds) for name, ds in splits.items()},
        "label_distribution": {
            name: _label_distribution(ds) for name, ds in splits.items()
        },
        "token_lengths_train_sample": _token_length_stats(
            sample_texts, tokenizer, max_length
        ),
    }


def prepare_datasets(
    tokenizer,
    val_fraction: float = 0.1,
    seed: int = DEFAULT_SEED,
    max_length: int = DEFAULT_MAX_LENGTH,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
):
    """Full prep: returns (tokenized_splits, raw_splits, stats)."""
    raw_splits = load_ag_news_splits(
        val_fraction=val_fraction,
        seed=seed,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        max_test_samples=max_test_samples,
    )
    stats = compute_stats(raw_splits, tokenizer, max_length=max_length)
    tokenized = tokenize_splits(raw_splits, tokenizer, max_length=max_length)
    return tokenized, raw_splits, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare AG News data and stats.")
    parser.add_argument("--tokenizer", default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument(
        "--save-tokenized",
        action="store_true",
        help="Also save the tokenized splits to <output-dir>/tokenized.",
    )
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.tokenizer)
    tokenized, _raw, stats = prepare_datasets(
        tokenizer,
        val_fraction=args.val_fraction,
        seed=args.seed,
        max_length=args.max_length,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    stats_path = os.path.join(args.output_dir, "stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    if args.save_tokenized:
        for name, ds in tokenized.items():
            ds.save_to_disk(os.path.join(args.output_dir, "tokenized", name))

    print(f"Dataset: {stats['dataset']}  labels={stats['labels']}")
    for name, size in stats["split_sizes"].items():
        dist = stats["label_distribution"][name]
        pretty = ", ".join(f"{k}={v['count']}" for k, v in dist.items())
        print(f"  {name:10s} n={size:6d}  ({pretty})")
    tl = stats["token_lengths_train_sample"]
    print(
        f"Token lengths (train sample n={tl['sample_size']}): "
        f"mean={tl['mean']:.1f} p50={tl['p50']:.0f} p95={tl['p95']:.0f} "
        f"max={tl['max']}  truncated@{tl['max_length_setting']}="
        f"{tl['fraction_truncated_at_max_length']:.2%}"
    )
    print(f"Stats written to {stats_path}")


if __name__ == "__main__":
    main()
