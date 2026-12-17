import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from .config import GENERATOR_MODEL
from .data import format_passage


class Generator:
    """FLAN-T5 used for answering AND for claim conversion."""

    def __init__(self, model_name=GENERATOR_MODEL):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Generator device:", self.device)
        assert self.device == "cuda", "No GPU found"      
        self.tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        if self.device == "cuda":
            model = model.to(torch.bfloat16)           # T5 can overflow in fp16
        self.model = model.to(self.device).eval()
        self.run("Say hi.", 64, 4)                      # warm-up so the first latency is fair

    def run(self, prompt, max_in=1024, max_new=32):
        x = self.tok(prompt, return_tensors="pt", truncation=True, max_length=max_in).to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**x, max_new_tokens=max_new)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()

    def answer(self, question, passages):
        ctx = "\n".join(format_passage(p) for p in passages)
        return self.run(
            "Answer the question using the context. Reply with a short phrase.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:")

    def answer_direct(self, question):
        return self.run(
            f"Answer the question. Reply with a short phrase.\n\nQuestion: {question}\nAnswer:", 256)
