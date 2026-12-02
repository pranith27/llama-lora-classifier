"""Shared model/tokenizer loading helpers.

Used by training, evaluation, inference, and the Gradio app so every entry
point builds the model exactly the same way.
"""

from __future__ import annotations

import os

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import ID2LABEL, LABEL2ID, NUM_LABELS, TrainConfig


def load_tokenizer(model_id: str):
    """Load a tokenizer and give it a pad token.

    Llama tokenizers ship without a pad token; sequence classification with
    batched padding needs one, so we reuse the EOS token (standard practice
    for Llama classification fine-tuning).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Right padding: the classification head pools the last non-pad token
    # using the attention mask, so right padding is correct here.
    tokenizer.padding_side = "right"
    return tokenizer


def _load_seq_cls(model_id: str, dtype: torch.dtype, **kwargs):
    """AutoModelForSequenceClassification.from_pretrained across versions.

    transformers renamed `torch_dtype` to `dtype` (4.56+); try the new
    spelling first, fall back to the old one.
    """
    try:
        return AutoModelForSequenceClassification.from_pretrained(
            model_id, dtype=dtype, **kwargs
        )
    except TypeError:
        return AutoModelForSequenceClassification.from_pretrained(
            model_id, torch_dtype=dtype, **kwargs
        )


def build_base_model(base_model: str, dtype: torch.dtype | None = None):
    """Load the base model as a sequence-classification model.

    The classification head (`score`) is randomly initialized here and is
    trained alongside the LoRA adapters (see `apply_lora`).
    """
    if dtype is None:
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = _load_seq_cls(
        base_model,
        dtype,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    # The base model was pretrained for causal LM; disable the KV cache for
    # training/inference classification (also silences a Trainer warning).
    model.config.use_cache = False
    return model


def apply_lora(model, cfg: TrainConfig):
    """Wrap a base classification model with LoRA adapters.

    `modules_to_save=["score"]` keeps the randomly initialized
    classification head fully trainable — without it the head would stay
    frozen at its random initialization and the model could not learn.
    """
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        modules_to_save=["score"],
        task_type="SEQ_CLS",
        bias="none",
    )
    return get_peft_model(model, lora_config)


def count_parameters(model) -> dict:
    """Return total / trainable parameter counts and the trainable fraction."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_fraction": (trainable / total) if total else 0.0,
    }


def load_trained_model(base_model: str, adapter_dir: str | None):
    """Load a trained classifier for evaluation / inference.

    If `adapter_dir` contains a PEFT adapter, the base model is loaded and
    the adapter applied on top. If `adapter_dir` is a full model directory
    (e.g. a merged model), it is loaded directly. If `adapter_dir` is None,
    the bare base model is returned (useful for smoke tests).
    """
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    if adapter_dir and os.path.isfile(os.path.join(adapter_dir, "adapter_config.json")):
        base = build_base_model(base_model, dtype=dtype)
        model = PeftModel.from_pretrained(base, adapter_dir)
    elif adapter_dir:
        model = _load_seq_cls(adapter_dir, dtype)
        model.config.use_cache = False
    else:
        model = build_base_model(base_model, dtype=dtype)
    model.eval()
    return model


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
