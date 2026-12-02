"""Inference: classify a text with the LoRA fine-tuned model.

Usage:
    python -m src.inference --adapter-dir outputs/llama32-1b-agnews-lora \
        --text "The striker scored twice in the final minutes of the match."
"""

from __future__ import annotations

import argparse
import json

import torch

from src.config import DEFAULT_BASE_MODEL, DEFAULT_MAX_LENGTH, ID2LABEL, LABELS
from src.model_utils import load_tokenizer, load_trained_model, pick_device


class TextClassifier:
    """Loads base model + LoRA adapter once and serves predictions."""

    def __init__(
        self,
        base_model: str = DEFAULT_BASE_MODEL,
        adapter_dir: str | None = None,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: torch.device | None = None,
    ):
        self.base_model = base_model
        self.adapter_dir = adapter_dir
        self.max_length = max_length
        self.device = device or pick_device()
        # Tokenizer may live with the adapter (saved at train time); prefer
        # it, but fall back to the base model's tokenizer if absent.
        try:
            self.tokenizer = load_tokenizer(adapter_dir or base_model)
        except OSError:
            self.tokenizer = load_tokenizer(base_model)
        self.model = load_trained_model(base_model, adapter_dir).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_batch(self, texts: list[str]) -> list[dict]:
        """Return one prediction dict per input text.

        Each dict: {"label": str, "label_id": int,
                    "probabilities": {label: probability, ...}}
        Probabilities are a softmax over the 4 class logits and sum to 1.
        """
        if not texts:
            return []
        encoded = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**encoded).logits
        probs = torch.softmax(logits.float(), dim=-1).cpu()
        results = []
        for row in probs:
            label_id = int(torch.argmax(row).item())
            results.append(
                {
                    "label": ID2LABEL[label_id],
                    "label_id": label_id,
                    "probabilities": {
                        LABELS[i]: float(row[i]) for i in range(len(LABELS))
                    },
                }
            )
        return results

    def predict(self, text: str) -> dict:
        return self.predict_batch([text])[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a text with the LoRA model.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-dir", default="outputs/llama32-1b-agnews-lora")
    parser.add_argument("--text", required=True, help="Text to classify.")
    args = parser.parse_args()

    classifier = TextClassifier(base_model=args.base_model, adapter_dir=args.adapter_dir)
    result = classifier.predict(args.text)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
