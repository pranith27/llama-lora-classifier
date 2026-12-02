# GPU-ready image for training and serving the LoRA classifier.
#
# Build:
#   docker build -t llm-classifier-lora .
#
# Serve (GPU):
#   docker run --gpus all -p 7860:7860 -e HF_TOKEN=<your_hf_token> \
#       -v $PWD/outputs:/app/outputs llm-classifier-lora
#
# Train (GPU):
#   docker run --gpus all -e HF_TOKEN=<your_hf_token> \
#       -v $PWD/outputs:/app/outputs llm-classifier-lora \
#       python -m src.train --output-dir outputs/llama32-1b-agnews-lora
#
# Notes:
# - Llama 3.2 weights are gated: accept the license on Hugging Face and
#   pass HF_TOKEN so the base model can download.
# - Mount your trained adapter at /app/outputs/llama32-1b-agnews-lora
#   (or bake it into the image with an extra COPY step).
# - CPU-only serving also works (drop --gpus); it is slower but fine for
#   demos with the 1B model.

FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

WORKDIR /app

# System deps (git is needed by some HF hub operations)
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/
COPY tests/ tests/

# Gradio default port
EXPOSE 7860

# Default: serve the Gradio app. Override the command to train/evaluate.
CMD ["python", "-m", "src.app", \
     "--adapter-dir", "outputs/llama32-1b-agnews-lora", \
     "--host", "0.0.0.0", "--port", "7860"]
