"""Shared configuration for the LoRA text-classification project.

Single source of truth for the label space, default model, and default
hyper-parameters so training, evaluation, inference, and the Gradio app
can never drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# AG News label space (order matches the `ag_news` dataset's ClassLabel names).
LABELS: list[str] = ["World", "Sports", "Business", "Sci/Tech"]
LABEL2ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {i: label for label, i in LABEL2ID.items()}
NUM_LABELS: int = len(LABELS)

# Default base model: Llama 3.2 1B (gated on Hugging Face; needs an HF token
# and acceptance of the Llama 3.2 Community License).
DEFAULT_BASE_MODEL = "meta-llama/Llama-3.2-1B"

# Tiny public checkpoint used only for the CPU smoke test / unit tests.
# It proves the code paths run; its metrics are meaningless by design.
TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"

DATASET_NAME = "fancyzhx/ag_news"

# AG News articles are short (title + description). 256 tokens covers the
# overwhelming majority of examples; data_prep reports the length stats.
DEFAULT_MAX_LENGTH = 256

DEFAULT_SEED = 42


@dataclass
class TrainConfig:
    """Default training configuration (all values overridable via CLI)."""

    base_model: str = DEFAULT_BASE_MODEL
    output_dir: str = "outputs/llama32-1b-agnews-lora"
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    # Optimization
    learning_rate: float = 2e-4
    num_epochs: float = 3.0
    train_batch_size: int = 16
    eval_batch_size: int = 32
    grad_accum_steps: int = 1
    warmup_ratio: float = 0.06
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    # Data
    max_length: int = DEFAULT_MAX_LENGTH
    val_fraction: float = 0.1
    seed: int = DEFAULT_SEED
    # Optional caps (used by the smoke test and quick experiments)
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None
    max_steps: int = -1
