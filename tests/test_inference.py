"""Inference output validity, using the tiny model + a saved LoRA adapter.

The adapter here is untrained (random LoRA weights) — these tests check
that the serving path produces well-formed outputs, not that it is
accurate. Accuracy is covered by the full training run + evaluation.
"""

import pytest

from src.config import LABELS, TINY_MODEL, TrainConfig
from src.inference import TextClassifier
from src.model_utils import apply_lora, build_base_model, load_tokenizer

SAMPLE_TEXTS = [
    "The home team scored a late goal to win the championship final.",
    "Stocks climbed after the central bank held interest rates steady.",
    "Astronomers detected a new exoplanet in the habitable zone of its star.",
]


@pytest.fixture(scope="module")
def classifier(tmp_path_factory):
    """Build tiny base + LoRA adapter, save it, reload through TextClassifier."""
    adapter_dir = tmp_path_factory.mktemp("adapter")
    tokenizer = load_tokenizer(TINY_MODEL)
    model = build_base_model(TINY_MODEL)
    model = apply_lora(model, TrainConfig(base_model=TINY_MODEL, lora_r=4, lora_alpha=8))
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    return TextClassifier(base_model=TINY_MODEL, adapter_dir=str(adapter_dir))


def test_predict_output_validity(classifier):
    result = classifier.predict(SAMPLE_TEXTS[0])
    assert result["label"] in LABELS
    assert 0 <= result["label_id"] < len(LABELS)
    assert LABELS[result["label_id"]] == result["label"]

    probs = result["probabilities"]
    assert set(probs.keys()) == set(LABELS)
    assert all(0.0 <= p <= 1.0 for p in probs.values())
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)
    # Predicted label must be the argmax of the probability distribution.
    assert result["label"] == max(probs, key=probs.get)


def test_predict_batch(classifier):
    results = classifier.predict_batch(SAMPLE_TEXTS)
    assert len(results) == len(SAMPLE_TEXTS)
    for result in results:
        assert result["label"] in LABELS
        assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)


def test_predict_batch_empty(classifier):
    assert classifier.predict_batch([]) == []


def test_predict_handles_long_text(classifier):
    long_text = " ".join(["The market moved sharply today."] * 200)
    result = classifier.predict(long_text)  # must truncate, not crash
    assert result["label"] in LABELS
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
