"""LoRA fine-tuning of Llama 3.2 for AG News text classification.

Examples
--------
Full run (GPU, needs HF access to the gated Llama 3.2 weights):
    python -m src.train --base-model meta-llama/Llama-3.2-1B \
        --output-dir outputs/llama32-1b-agnews-lora

CPU smoke test (tiny public model, a few steps, proves the pipeline):
    python -m src.train --smoke-test

Outputs in --output-dir:
    adapter_model.safetensors / adapter_config.json   (LoRA adapter)
    tokenizer files
    train_metrics.json   (config, parameter counts, final eval metrics)
    dataset_stats.json   (split sizes, label balance, token lengths)
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.config import TrainConfig
from src.data_prep import prepare_datasets
from src.model_utils import (
    apply_lora,
    build_base_model,
    count_parameters,
    load_tokenizer,
)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def build_training_arguments(cfg: TrainConfig) -> TrainingArguments:
    on_cuda = torch.cuda.is_available()
    smoke = cfg.max_steps > 0
    # transformers 5.x removed `warmup_ratio`; there `warmup_steps` takes a
    # float in [0, 1) as a ratio. Support both spellings.
    import inspect

    if "warmup_ratio" in inspect.signature(TrainingArguments.__init__).parameters:
        warmup = {"warmup_ratio": cfg.warmup_ratio}
    else:
        warmup = {"warmup_steps": cfg.warmup_ratio}
    return TrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_epochs,
        max_steps=cfg.max_steps,
        **warmup,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        lr_scheduler_type="cosine",
        logging_steps=5 if smoke else 50,
        eval_strategy="steps" if smoke else "epoch",
        eval_steps=cfg.max_steps if smoke else None,
        save_strategy="no" if smoke else "epoch",
        load_best_model_at_end=not smoke,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        bf16=on_cuda,
        seed=cfg.seed,
        data_seed=cfg.seed,
        report_to=[],
        remove_unused_columns=False,
    )


def train(cfg: TrainConfig) -> dict:
    """Run training end to end; returns the metrics dict that is also saved."""
    set_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)

    tokenizer = load_tokenizer(cfg.base_model)
    tokenized, _raw, stats = prepare_datasets(
        tokenizer,
        val_fraction=cfg.val_fraction,
        seed=cfg.seed,
        max_length=cfg.max_length,
        max_train_samples=cfg.max_train_samples,
        max_val_samples=cfg.max_val_samples,
        max_test_samples=cfg.max_test_samples,
    )
    with open(os.path.join(cfg.output_dir, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    model = build_base_model(cfg.base_model)
    model = apply_lora(model, cfg)
    params = count_parameters(model)
    print(
        f"Base model: {cfg.base_model}\n"
        f"Parameters: total={params['total_params']:,}  "
        f"trainable={params['trainable_params']:,}  "
        f"({params['trainable_fraction']:.2%} of the model is trained)"
    )
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=build_training_arguments(cfg),
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    final_eval = trainer.evaluate(tokenized["validation"])

    # Save the LoRA adapter + tokenizer (adapter is a few MB, not GB).
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    metrics = {
        "base_model": cfg.base_model,
        "task": "AG News 4-class topic classification",
        "lora": {
            "r": cfg.lora_r,
            "alpha": cfg.lora_alpha,
            "dropout": cfg.lora_dropout,
            "target_modules": cfg.target_modules,
            "modules_to_save": ["score"],
        },
        "training": {
            "learning_rate": cfg.learning_rate,
            "num_epochs": cfg.num_epochs,
            "max_steps": cfg.max_steps,
            "train_batch_size": cfg.train_batch_size,
            "eval_batch_size": cfg.eval_batch_size,
            "grad_accum_steps": cfg.grad_accum_steps,
            "warmup_ratio": cfg.warmup_ratio,
            "max_length": cfg.max_length,
            "seed": cfg.seed,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        },
        "parameters": params,
        "dataset_split_sizes": stats["split_sizes"],
        "final_validation_metrics": {
            k: float(v) for k, v in final_eval.items() if isinstance(v, (int, float))
        },
    }
    metrics_path = os.path.join(cfg.output_dir, "train_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"\nDone. Validation accuracy={final_eval.get('eval_accuracy', float('nan')):.4f} "
        f"macro-F1={final_eval.get('eval_f1_macro', float('nan')):.4f}"
    )
    print(f"Adapter + tokenizer saved to {cfg.output_dir}")
    print(f"Metrics saved to {metrics_path}")
    return metrics


def parse_args() -> TrainConfig:
    defaults = TrainConfig()
    p = argparse.ArgumentParser(description="LoRA fine-tune Llama 3.2 on AG News.")
    p.add_argument("--base-model", default=defaults.base_model)
    p.add_argument("--output-dir", default=defaults.output_dir)
    p.add_argument("--lora-r", type=int, default=defaults.lora_r)
    p.add_argument("--lora-alpha", type=int, default=defaults.lora_alpha)
    p.add_argument("--lora-dropout", type=float, default=defaults.lora_dropout)
    p.add_argument(
        "--target-modules",
        default=",".join(defaults.target_modules),
        help="Comma-separated module names to adapt (Llama-style attention by default).",
    )
    p.add_argument("--lr", type=float, default=defaults.learning_rate)
    p.add_argument("--epochs", type=float, default=defaults.num_epochs)
    p.add_argument("--train-batch-size", type=int, default=defaults.train_batch_size)
    p.add_argument("--eval-batch-size", type=int, default=defaults.eval_batch_size)
    p.add_argument("--grad-accum-steps", type=int, default=defaults.grad_accum_steps)
    p.add_argument("--max-length", type=int, default=defaults.max_length)
    p.add_argument("--val-fraction", type=float, default=defaults.val_fraction)
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-val-samples", type=int, default=None)
    p.add_argument("--max-test-samples", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run the CPU smoke test (tiny model, few steps) instead of training.",
    )
    args = p.parse_args()

    if args.smoke_test:
        from src.smoke_test import run_smoke_test

        run_smoke_test()
        raise SystemExit(0)

    return TrainConfig(
        base_model=args.base_model,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[m.strip() for m in args.target_modules.split(",") if m.strip()],
        learning_rate=args.lr,
        num_epochs=args.epochs,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_length=args.max_length,
        val_fraction=args.val_fraction,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    train(parse_args())
