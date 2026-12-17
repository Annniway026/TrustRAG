import re
import string
from collections import Counter


def normalize(text):
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(pred, gold):
    p, g = pred.split(), gold.split()
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def score(prediction, golds):
    """EM / F1 / Acc against a list of acceptable gold answers (best over golds).
    Acc = a gold answer appears inside the prediction. An abstention ("") scores 0."""
    p = normalize(prediction)
    gs = [normalize(g) for g in golds]
    return {
        "em": max(float(p == g) for g in gs),
        "f1": max(token_f1(p, g) for g in gs),
        "acc": float(bool(p) and any(g and f" {g} " in f" {p} " for g in gs)),
    }
