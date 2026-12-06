"""Adaptive-RAG's question-only T5 classifier and upstream prompt assets."""

import hashlib
import json
from pathlib import Path

from .models import ModelError

LABEL_ROUTES = {"A": "direct", "B": "single", "C": "multi"}
PROMPTS = Path(__file__).parent / "prompts" / "adaptive_rag"


def checkpoint_digest(path):
    path = Path(path)
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"No local classifier checkpoint at {path}; train or import a fine-tuned T5 classifier first.")
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.relative_to(path).as_posix().encode())
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


class ComplexityClassifier:
    """Separate fine-tuned T5; raw question in, A/B/C out, without a routing prompt."""

    def __init__(self, checkpoint, device="auto"):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.metadata = {"checkpoint_sha256": checkpoint_digest(checkpoint),
                         "protocol": "question-only-ABC-v1", "max_input_tokens": 384}
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(checkpoint), local_files_only=True).to(self.device).eval()
        if self.model.config.model_type != "t5":
            raise ModelError("Adaptive-RAG requires a fine-tuned T5 classifier.")

    def route(self, question):
        inputs = self.tokenizer(question.strip(), return_tensors="pt", truncation=True, max_length=384)
        with self.torch.inference_mode():
            output = self.model.generate(**{k: v.to(self.device) for k, v in inputs.items()},
                                         do_sample=False, num_beams=1, max_length=30)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        label = self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
        if label not in LABEL_ROUTES:
            raise ModelError(f"Classifier returned invalid complexity label {label!r}; expected A/B/C.")
        return LABEL_ROUTES[label]


def demonstrations(dataset, kind):
    dataset = "trivia" if dataset == "triviaqa" else dataset
    path = PROMPTS / f"{dataset}-{kind}.json"
    if not path.is_file():
        raise ModelError(f"Missing official prompt asset: {path}")
    return [row["text"] for row in json.loads(path.read_text(encoding="utf-8"))]
