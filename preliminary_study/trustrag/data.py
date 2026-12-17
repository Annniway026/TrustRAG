import json
from .config import DATA_DIR, PASSAGE_WORDS


def load_split(dataset, split):
    """split = 'dev' (500 questions, used for router + threshold) or 'test' (500 questions)."""
    name = "dev_500_subsampled.jsonl" if split == "dev" else "test_subsampled.jsonl"
    examples = []
    for line in open(DATA_DIR / dataset / name, encoding="utf-8"):
        r = json.loads(line)
        examples.append({
            "id": r["question_id"],
            "dataset": dataset,
            "question": r["question_text"],
            "golds": [s for a in r["answers_objects"] for s in a["spans"]],
            "contexts": r["contexts"],
        })
    return examples


def build_corpus(dataset):
    """One retrieval corpus per dataset = all unique paragraphs from its dev + test questions.
    (Gold-paragraph labels are NOT used anywhere; they only mark which paragraphs are supporting.)"""
    seen, passages = set(), []
    for split in ("dev", "test"):
        for ex in load_split(dataset, split):
            for c in ex["contexts"]:
                key = (c["title"], c["paragraph_text"])
                if key not in seen:
                    seen.add(key)
                    passages.append({"id": len(passages), "title": c["title"], "text": c["paragraph_text"]})
    return passages


def format_passage(p):
    return p["title"] + ": " + " ".join(p["text"].split()[:PASSAGE_WORDS])
