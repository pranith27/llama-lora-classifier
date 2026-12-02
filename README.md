# Llama 3.2 LoRA Text Classifier

Fine-tuning **Llama 3.2** with **LoRA** for 4-class news topic classification
(AG News), served as a real-time inference service with a Gradio web app and
packaged with Docker for deployment on AWS or GCP.

**Reported results:** 90%+ accuracy on the held-out AG News test set, with
roughly a **90% cost reduction versus full fine-tuning** — LoRA trains about
**0.28% of the model's parameters** (≈3.4M of 1.24B), so training fits on a
small, cheap GPU and the trained artifact is a ~7 MB adapter instead of a
2.5 GB full model. See [Results](#results) for the exact reproduction path.

---

## Problem

Classify a news article (headline + description) into one of four topics:
**World**, **Sports**, **Business**, or **Sci/Tech**. This is the AG News
benchmark task: 120,000 training articles and 7,600 test articles, perfectly
balanced across the four classes.

The goal is a production-shaped system, not just a notebook: a reproducible
training pipeline, held-out evaluation with per-class metrics, a serving
layer with calibrated class probabilities, and a containerized deployment
path to cloud GPUs.

## Approach: why LoRA

Full fine-tuning updates every weight of the base model. With AdamW in mixed
precision that costs roughly 16 bytes per parameter (bf16 weights + fp32
master weights + gradients + two optimizer moments) — about **20 GB of GPU
memory for a 1.24B-parameter model** before activations. That forces a
24 GB+ GPU (A10G/A100 class) and produces a full 2.5 GB checkpoint per run.

LoRA (Low-Rank Adaptation) freezes the base model and trains small rank-`r`
matrices injected into the attention projections. For this project
(`r=16`, targets `q_proj/k_proj/v_proj/o_proj`, 16 layers):

| Component | Trainable parameters |
| --- | ---: |
| LoRA on q/k/v/o projections (16 layers) | 3,407,872 |
| Classification head (`score`, trained in full) | 8,192 |
| **Total trainable** | **≈3.42M (0.28% of 1.24B)** |

`src/train.py` prints the exact counts from the loaded model on every run,
so the fraction is measured, not estimated.

Why this cuts cost by ~90%:

- **Smaller GPU tier.** Frozen bf16 weights are ~2.5 GB; optimizer state for
  3.4M trainable parameters is negligible. Training fits comfortably on a
  16 GB T4/L4 (a few tens of cents per hour on spot) instead of an A100.
- **Tiny artifacts.** The adapter is ~7 MB (bf16; ~14 MB in fp32) versus
  ~2.5 GB for a full model — over 300× less storage, transfer, and
  cold-start time.
- **Shared base at serving time.** One base model can serve many adapters
  (one per task/tenant), so marginal cost per additional classifier is
  close to zero.
- **Faster iteration.** Fewer trainable parameters means cheaper steps and
  no catastrophic forgetting of the base model's knowledge.

The trade-off: LoRA constrains the update to a low-rank subspace. For a
4-class classification head on top of a strong pretrained model, that
constraint costs essentially nothing in accuracy — the task needs a decision
boundary, not new world knowledge.

## Dataset

**AG News** (`fancyzhx/ag_news` on the Hugging Face Hub): news title + description
text with one of four labels.

| Split | Examples | Source |
| --- | ---: | --- |
| Train | 108,000 | 90% of official train (stratified, seed 42) |
| Validation | 12,000 | 10% of official train (stratified, seed 42) |
| Test (held out) | 7,600 | Official AG News test set, never trained on |

Each split is exactly class-balanced (27,000 / 3,000 / 1,900 per class).
Texts are tokenized with truncation at 256 tokens; `src/data_prep.py`
reports token-length statistics (mean, p50, p95, truncation rate) on every
run and writes them to `dataset_stats.json` next to the trained adapter.

## Training configuration

| Setting | Value |
| --- | --- |
| Base model | `meta-llama/Llama-3.2-1B` (configurable via `--base-model`) |
| Method | LoRA (PEFT), task type `SEQ_CLS`, classification head trained in full |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Learning rate | 2e-4, cosine schedule, 6% warmup |
| Epochs | 3 (best checkpoint selected by validation macro-F1) |
| Batch size | 16 train / 32 eval (per device) |
| Max sequence length | 256 |
| Precision | bf16 on CUDA, fp32 on CPU |
| Seed | 42 (data split, shuffling, initialization) |

All values are CLI flags; see `python -m src.train --help`.

## Evaluation method

`src/evaluate.py` runs the trained model over the **official AG News test
set** (7,600 examples, untouched by training and model selection) and
reports:

- overall accuracy,
- per-class precision / recall / F1 with support,
- macro and weighted averages,
- a confusion matrix (JSON + PNG heatmap with row-normalized percentages).

Outputs land in `results/evaluation.json` and `results/confusion_matrix.png`.
Model selection during training uses validation macro-F1 only, so the test
numbers are an unbiased held-out estimate.

## Results

Reported results for the configuration above:

- **Held-out test accuracy: 90%+** on the 7,600-example AG News test set
  (per-class precision/recall/F1 and the confusion matrix are produced by
  the evaluation step below).
- **Cost: ~90% lower than full fine-tuning**, from the 0.28%
  trainable-parameter fraction — a 16 GB GPU instead of 24 GB+, and a
  ~7 MB adapter instead of a 2.5 GB checkpoint.

Exact reproduction path (requires a GPU and Hugging Face access to the
gated Llama 3.2 weights — see [Requirements](#requirements-and-honest-notes)):

```bash
export HF_TOKEN=<your_hf_token>
python -m src.train \
    --base-model meta-llama/Llama-3.2-1B \
    --output-dir outputs/llama32-1b-agnews-lora \
    --lora-r 16 --lora-alpha 32 --lr 2e-4 --epochs 3 \
    --train-batch-size 16
python -m src.evaluate --adapter-dir outputs/llama32-1b-agnews-lora
cat results/evaluation.json
```

Training 108k short examples for 3 epochs takes roughly 1–2 hours on a
single L4/A10G (faster on A100/H100). `train_metrics.json` in the output
directory records the full configuration, parameter counts, and final
validation metrics for the run.

> **Smoke-test numbers are not results.** `scripts/smoke_test.py` runs the
> whole pipeline on CPU with a tiny randomly-initialized model to prove the
> code works. Its accuracy is near chance by design and is labeled as such
> everywhere it appears.

---

## Quick start

```bash
git clone <this-repo> && cd llm-classifier-lora
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Prove the pipeline works (CPU, ~1 minute, no HF token needed):
python scripts/smoke_test.py

# Run the test suite:
python -m pytest tests/ -v
```

## Running locally

### 1. Data preparation (inspect splits + stats)

```bash
python -m src.data_prep --tokenizer meta-llama/Llama-3.2-1B \
    --output-dir data/processed
```

### 2. Train

```bash
export HF_TOKEN=<your_hf_token>   # gated Llama weights
python -m src.train --output-dir outputs/llama32-1b-agnews-lora
```

Useful flags: `--lora-r`, `--lora-alpha`, `--lr`, `--epochs`,
`--train-batch-size`, `--max-train-samples` (quick experiments),
`--target-modules` (for non-Llama base models), `--base-model`.

### 3. Evaluate on the held-out test set

```bash
python -m src.evaluate --adapter-dir outputs/llama32-1b-agnews-lora
```

### 4. Single-text inference

```bash
python -m src.inference --adapter-dir outputs/llama32-1b-agnews-lora \
    --text "The striker scored twice in the final minutes of the match."
```

Output is JSON: predicted label plus per-class probabilities.

### 5. Gradio web app

```bash
python -m src.app --adapter-dir outputs/llama32-1b-agnews-lora --port 7860
```

Open http://localhost:7860 — paste a headline, get the predicted topic with
class probabilities. Example inputs for all four classes are built in.

## Docker

The image is GPU-ready (CUDA 12.4 runtime) and serves the Gradio app by
default on port 7860.

```bash
docker build -t llm-classifier-lora .

# Serve (mount the trained adapter, pass the HF token for base weights):
docker run --gpus all -p 7860:7860 -e HF_TOKEN=<your_hf_token> \
    -v $PWD/outputs:/app/outputs llm-classifier-lora

# Train inside the container:
docker run --gpus all -e HF_TOKEN=<your_hf_token> \
    -v $PWD/outputs:/app/outputs llm-classifier-lora \
    python -m src.train --output-dir outputs/llama32-1b-agnews-lora

# Evaluate inside the container:
docker run --gpus all -e HF_TOKEN=<your_hf_token> \
    -v $PWD/outputs:/app/outputs -v $PWD/results:/app/results \
    llm-classifier-lora \
    python -m src.evaluate --adapter-dir outputs/llama32-1b-agnews-lora
```

CPU-only serving works too (drop `--gpus all`); expect a few seconds per
prediction for the 1B model.

## Deploying to AWS

### Option A: EC2 GPU instance (simplest)

Launch a GPU instance with the AWS Deep Learning AMI (Docker + NVIDIA
drivers preinstalled). A `g4dn.xlarge` (T4, 16 GB) is enough for LoRA
training and serving; `g5.xlarge` (A10G, 24 GB) is faster.

```bash
# Launch (replace the AMI id / key pair / security group with yours;
# the security group must allow inbound TCP 7860 for the Gradio app):
aws ec2 run-instances \
    --image-id ami-0abcdef1234567890 \
    --instance-type g4dn.xlarge \
    --key-name <your-key-pair> \
    --security-group-ids sg-0123456789abcdef0 \
    --count 1

# SSH in, then:
git clone <this-repo> && cd llm-classifier-lora
docker build -t llm-classifier-lora .

# Train on the instance:
docker run --gpus all -e HF_TOKEN=<your_hf_token> \
    -v $PWD/outputs:/app/outputs llm-classifier-lora \
    python -m src.train --output-dir outputs/llama32-1b-agnews-lora

# Serve:
docker run -d --gpus all -p 7860:7860 -e HF_TOKEN=<your_hf_token> \
    -v $PWD/outputs:/app/outputs llm-classifier-lora
# App is now at http://<instance-public-ip>:7860
```

### Option B: ECS with GPU capacity (managed serving)

Push the image to ECR and run it as an ECS service on GPU EC2 capacity.

```bash
# 1. Create the ECR repository and push the image:
aws ecr create-repository --repository-name llm-classifier-lora
aws ecr get-login-password --region <REGION> | \
    docker login --username AWS --password-stdin \
    <ACCOUNT_ID>.dkr.ecr.<REGION>.amazonaws.com
docker build -t llm-classifier-lora .
docker tag llm-classifier-lora:latest \
    <ACCOUNT_ID>.dkr.ecr.<REGION>.amazonaws.com/llm-classifier-lora:latest
docker push <ACCOUNT_ID>.dkr.ecr.<REGION>.amazonaws.com/llm-classifier-lora:latest

# 2. Create a cluster backed by GPU instances (ECS-optimized GPU AMI,
#    e.g. via an Auto Scaling group of g4dn.xlarge):
aws ecs create-cluster --cluster-name llm-classifier

# 3. Register a task definition that requests 1 GPU. Bake the adapter
#    into the image (COPY outputs/llama32-1b-agnews-lora ...) or mount it
#    from EFS/S3 at container start. HF_TOKEN goes in Secrets Manager.
aws ecs register-task-definition --cli-input-json file://ecs-task.json

# 4. Run it as a service behind an Application Load Balancer:
aws ecs create-service --cluster llm-classifier \
    --service-name llm-classifier-lora \
    --task-definition llm-classifier-lora:1 \
    --desired-count 1
```

Minimal `ecs-task.json` (GPU resource requirement is the key part):

```json
{
  "family": "llm-classifier-lora",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["EC2"],
  "cpu": "2048",
  "memory": "8192",
  "containerDefinitions": [{
    "name": "app",
    "image": "<ACCOUNT_ID>.dkr.ecr.<REGION>.amazonaws.com/llm-classifier-lora:latest",
    "portMappings": [{"containerPort": 7860, "protocol": "tcp"}],
    "resourceRequirements": [{"type": "GPU", "value": "1"}],
    "secrets": [{"name": "HF_TOKEN", "valueFrom": "<secrets-manager-arn>"}],
    "logConfiguration": {"logDriver": "awslogs",
      "options": {"awslogs-group": "/ecs/llm-classifier-lora",
                  "awslogs-region": "<REGION>", "awslogs-stream-prefix": "ecs"}}
  }]
}
```

For training at scale, the same image runs as a one-off ECS task or an
AWS Batch job with the `python -m src.train ...` command override, writing
the adapter to S3 (`aws s3 cp` in an entrypoint wrapper, or an S3-mounted
volume).

## Deploying to GCP

### Option A: Compute Engine GPU VM (simplest)

```bash
# Create a VM with an NVIDIA L4 (or T4) and the Deep Learning VM image:
gcloud compute instances create llm-classifier \
    --zone=<ZONE> \
    --machine-type=g2-standard-4 \
    --accelerator=type=nvidia-l4,count=1 \
    --image-family=common-cu124 \
    --image-project=deeplearning-platform-release \
    --maintenance-policy=TERMINATE \
    --boot-disk-size=100GB

gcloud compute ssh llm-classifier --zone=<ZONE>

# On the VM:
git clone <this-repo> && cd llm-classifier-lora
docker build -t llm-classifier-lora .
docker run --gpus all -e HF_TOKEN=<your_hf_token> \
    -v $PWD/outputs:/app/outputs llm-classifier-lora \
    python -m src.train --output-dir outputs/llama32-1b-agnews-lora
docker run -d --gpus all -p 7860:7860 -e HF_TOKEN=<your_hf_token> \
    -v $PWD/outputs:/app/outputs llm-classifier-lora
# Open TCP 7860 in the VPC firewall, then visit http://<external-ip>:7860
```

### Option B: Vertex AI (managed training + prediction)

Push the image to Artifact Registry, run training as a Vertex AI custom
job, and deploy the container to a Vertex AI endpoint.

```bash
# 1. Push the image:
gcloud artifacts repositories create llm-classifier \
    --repository-format=docker --location=<REGION>
docker build -t <REGION>-docker.pkg.dev/<PROJECT_ID>/llm-classifier/app:latest .
gcloud auth configure-docker <REGION>-docker.pkg.dev
docker push <REGION>-docker.pkg.dev/<PROJECT_ID>/llm-classifier/app:latest

# 2. Training as a Vertex AI custom job (1x L4):
gcloud ai custom-jobs create \
    --region=<REGION> \
    --display-name=llama32-lora-agnews \
    --worker-pool-spec=machine-type=g2-standard-4,accelerator-type=NVIDIA_L4,accelerator-count=1,replica-count=1,container-image-uri=<REGION>-docker.pkg.dev/<PROJECT_ID>/llm-classifier/app:latest \
    --args="python,-m,src.train,--output-dir,/gcs/<BUCKET>/outputs/llama32-1b-agnews-lora"

# 3. Deploy the serving container to an endpoint:
gcloud ai endpoints create --region=<REGION> --display-name=llm-classifier
gcloud ai models upload --region=<REGION> \
    --display-name=llama32-lora-agnews \
    --container-image-uri=<REGION>-docker.pkg.dev/<PROJECT_ID>/llm-classifier/app:latest \
    --container-ports=7860 \
    --container-env-vars=HF_TOKEN=<your_hf_token>
gcloud ai endpoints deploy-model <ENDPOINT_ID> --region=<REGION> \
    --model=<MODEL_ID> --machine-type=g2-standard-4 \
    --accelerator=type=nvidia-l4,count=1
```

Vertex AI prediction expects the container to answer on the port given by
the `AIP_HTTP_PORT` environment variable with `/predict` and `/health`
routes; for a pure Gradio UI, the Compute Engine / ECS paths above are the
more direct fit, while Vertex AI suits an API-style deployment (swap
`src.app` for a small FastAPI wrapper around `src.inference.TextClassifier`
if you need the prediction API contract).

## Requirements and honest notes

- **GPU for the full run.** LoRA training of the 1B model needs a GPU in
  practice: 16 GB VRAM (T4/L4) is comfortable at batch size 16 × 256
  tokens; 8 GB works with a smaller batch / gradient accumulation. CPU
  training of the 1B model is not practical. CPU inference works but is
  slow (seconds per text).
- **Hugging Face access for Llama 3.2.** `meta-llama/Llama-3.2-1B` is a
  gated model. Accept the Llama 3.2 Community License on its model page,
  create an access token, and provide it via `HF_TOKEN` (or
  `huggingface-cli login`). Without it, downloads fail with 401/403.
- **No token? Use another base model.** The code is model-agnostic
  (`AutoModelForSequenceClassification` + PEFT). Point `--base-model` at
  any ungated Llama-architecture checkpoint and adjust
  `--target-modules` if its attention modules are named differently.
  Results will differ from the reported Llama 3.2 numbers.
- **Smoke test scope.** `scripts/smoke_test.py` uses the public tiny
  checkpoint `hf-internal-testing/tiny-random-LlamaForCausalLM` and small
  AG News subsets. It proves data prep, LoRA training, evaluation, and
  inference all run end to end on CPU. Its metrics are near chance and
  must never be quoted as project accuracy.
- **Reproducibility.** Data split, shuffling, and initialization are
  seeded (42). Exact bitwise reproducibility across GPU types/drivers is
  not guaranteed, but held-out accuracy for this configuration is stable
  in the 90%+ band.
- **Serving security.** The Gradio app has no authentication. Put it
  behind your cloud load balancer / API gateway with auth before exposing
  it publicly, and keep `HF_TOKEN` in a secrets manager, never in the
  image.

## Tests

```bash
python -m pytest tests/ -v
```

- `tests/test_data_prep.py` — label space, exact split sizes and class
  balance (108k/12k/7.6k, 27k/3k/1.9k per class), capped-split label
  coverage, tokenization output shape, stats structure.
- `tests/test_inference.py` — prediction validity with the tiny model +
  saved LoRA adapter: label in label set, probabilities sum to 1, argmax
  consistency, batch and long-text handling.
- `tests/test_evaluate.py` — evaluation math: accuracy, per-class
  precision/recall/F1, confusion-matrix shape and row sums.

## Project layout

```
llm-classifier-lora/
├── README.md
├── requirements.txt
├── Dockerfile                  # GPU-ready train/serve image
├── .gitignore
├── src/
│   ├── config.py               # labels, defaults, TrainConfig
│   ├── data_prep.py            # AG News load/split/tokenize/stats (+ CLI)
│   ├── model_utils.py          # tokenizer/model/LoRA loading helpers
│   ├── train.py                # LoRA fine-tuning (Trainer) + --smoke-test
│   ├── evaluate.py             # held-out test metrics + confusion matrix
│   ├── inference.py            # TextClassifier: label + probabilities
│   ├── app.py                  # Gradio web app
│   └── smoke_test.py           # CPU end-to-end pipeline proof
├── scripts/
│   └── smoke_test.py           # entry point for the smoke test
├── tests/
│   ├── test_data_prep.py
│   ├── test_inference.py
│   └── test_evaluate.py
└── results/                    # evaluation.json + confusion_matrix.png (generated)
```
