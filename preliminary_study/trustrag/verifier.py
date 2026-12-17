from minicheck.minicheck import MiniCheck
from .config import MODELS_DIR
from .data import format_passage
from .retriever import tokenize


class Verifier:
    """MiniCheck-Flan-T5-Large: probability that a claim is supported by the evidence."""

    def __init__(self, tau=0.5):
        MODELS_DIR.mkdir(exist_ok=True)
        self.scorer = MiniCheck(model_name="flan-t5-large", cache_dir=str(MODELS_DIR / "minicheck"))
        self.tau = tau

    def prob(self, claim, passages):
        if not passages:                                     # no evidence -> unsupported
            return 0.0
        words = set(tokenize(claim))                         # most claim-relevant passages first,
        ranked = sorted(passages, key=lambda p: -len(words & set(tokenize(p["title"] + " " + p["text"]))))
        doc = "\n".join(format_passage(p) for p in ranked)   # so they land in MiniCheck's first chunk
        _, probs, _, _ = self.scorer.score(docs=[doc], claims=[claim])
        return float(probs[0])
