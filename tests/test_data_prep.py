"""Data-preparation correctness: label space, splits, tokenization, stats."""

import pytest

from src.config import ID2LABEL, LABEL2ID, LABELS, NUM_LABELS, TINY_MODEL
from src.data_prep import load_ag_news_splits, prepare_datasets
from src.model_utils import load_tokenizer


def test_label_space():
    assert LABELS == ["World", "Sports", "Business", "Sci/Tech"]
    assert NUM_LABELS == 4
    assert LABEL2ID == {"World": 0, "Sports": 1, "Business": 2, "Sci/Tech": 3}
    assert ID2LABEL == {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


def test_full_split_sizes_and_balance():
    """Uncapped splits: 108k train / 12k val / 7.6k test, exactly balanced.

    AG News train has 30,000 examples per class; a stratified 90/10 split
    must give 27,000 / 3,000 per class. The official test set has 1,900
    per class. Exact counts prove the split logic and label mapping.
    """
    splits = load_ag_news_splits()
    assert len(splits["train"]) == 108_000
    assert len(splits["validation"]) == 12_000
    assert len(splits["test"]) == 7_600

    def per_class(ds):
        counts = [0] * NUM_LABELS
        for label in ds["label"]:
            counts[int(label)] += 1
        return counts

    assert per_class(splits["train"]) == [27_000] * 4
    assert per_class(splits["validation"]) == [3_000] * 4
    assert per_class(splits["test"]) == [1_900] * 4


def test_capped_splits_keep_all_labels():
    splits = load_ag_news_splits(
        max_train_samples=200, max_val_samples=80, max_test_samples=80
    )
    assert len(splits["train"]) == 200
    assert len(splits["validation"]) == 80
    assert len(splits["test"]) == 80
    for ds in splits.values():
        assert set(int(x) for x in ds["label"]) == {0, 1, 2, 3}


@pytest.fixture(scope="module")
def prepared():
    tokenizer = load_tokenizer(TINY_MODEL)
    return prepare_datasets(
        tokenizer,
        max_length=64,
        max_train_samples=120,
        max_val_samples=40,
        max_test_samples=40,
    )


def test_tokenization_output(prepared):
    tokenized, _raw, _stats = prepared
    example = tokenized["train"][0]
    assert {"input_ids", "attention_mask", "labels"} <= set(example.keys())
    assert len(example["input_ids"]) == len(example["attention_mask"])
    assert 0 < len(example["input_ids"]) <= 64
    assert 0 <= example["labels"] < NUM_LABELS
    # Attention mask is binary and covers the non-pad tokens.
    assert set(example["attention_mask"]) <= {0, 1}


def test_stats_structure(prepared):
    _tokenized, _raw, stats = prepared
    assert stats["labels"] == LABELS
    assert stats["split_sizes"] == {"train": 120, "validation": 40, "test": 40}
    for split_name, dist in stats["label_distribution"].items():
        total = sum(v["count"] for v in dist.values())
        assert total == stats["split_sizes"][split_name]
        assert set(dist.keys()) == set(LABELS)
        for v in dist.values():
            assert 0.0 <= v["fraction"] <= 1.0
    tl = stats["token_lengths_train_sample"]
    assert tl["sample_size"] == 120
    assert tl["mean"] > 0
    assert tl["p95"] >= tl["p50"]
    assert 0.0 <= tl["fraction_truncated_at_max_length"] <= 1.0
