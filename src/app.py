"""Gradio web app for real-time AG News topic classification.

Serves the LoRA fine-tuned Llama 3.2 classifier: paste a news text and get
the predicted topic (World / Sports / Business / Sci/Tech) with per-class
probabilities.

Run locally:
    python -m src.app --adapter-dir outputs/llama32-1b-agnews-lora --port 7860

In Docker (see Dockerfile / README):
    docker run --gpus all -p 7860:7860 -e HF_TOKEN=... llm-classifier-lora
"""

from __future__ import annotations

import argparse

import gradio as gr

from src.config import DEFAULT_BASE_MODEL, LABELS
from src.inference import TextClassifier

EXAMPLES = [
    "The United Nations Security Council voted on Tuesday to extend the "
    "peacekeeping mission for another year amid rising regional tensions.",
    "The striker scored twice in the final ten minutes as the home side "
    "came from behind to win the championship match 3-2.",
    "Shares rose sharply after the company reported quarterly earnings "
    "well above analyst expectations and raised its full-year guidance.",
    "Researchers have developed a new battery chemistry that charges in "
    "minutes and could double the range of electric vehicles.",
]


def build_app(classifier: TextClassifier) -> gr.Blocks:
    def classify(text: str) -> dict:
        if not text or not text.strip():
            return {label: 0.0 for label in LABELS}
        return classifier.predict(text)["probabilities"]

    with gr.Blocks(title="Llama 3.2 LoRA News Classifier") as app:
        gr.Markdown(
            "# Llama 3.2 (LoRA) News Topic Classifier\n"
            "Fine-tuned on AG News with LoRA adapters. Paste a news headline "
            "or article snippet to classify it as **World**, **Sports**, "
            "**Business**, or **Sci/Tech**."
        )
        with gr.Row():
            with gr.Column():
                text_in = gr.Textbox(
                    label="News text",
                    placeholder="Paste a headline or article snippet...",
                    lines=5,
                )
                submit = gr.Button("Classify", variant="primary")
            with gr.Column():
                label_out = gr.Label(label="Predicted topic", num_top_classes=4)
        submit.click(fn=classify, inputs=text_in, outputs=label_out)
        text_in.submit(fn=classify, inputs=text_in, outputs=label_out)
        gr.Examples(examples=EXAMPLES, inputs=text_in)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the classifier with Gradio.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-dir", default="outputs/llama32-1b-agnews-lora")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link.")
    args = parser.parse_args()

    print(f"Loading {args.base_model} + adapter {args.adapter_dir} ...")
    classifier = TextClassifier(base_model=args.base_model, adapter_dir=args.adapter_dir)
    app = build_app(classifier)
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
