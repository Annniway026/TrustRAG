"""Optional sanity check of the BM25 retriever (uses the is_supporting labels ONLY for this diagnostic).
Reports, per dataset: % of test questions whose top-5 contains at least one / all supporting paragraphs."""
from trustrag.config import DATASETS, MAX_CTX
from trustrag.data import load_split
from trustrag.retriever import BM25Retriever


def main():
    print(f"{'dataset':18}{'any-support@5':>15}{'all-support@5':>15}")
    for ds in DATASETS:
        retriever = BM25Retriever(ds)
        index = {(p["title"], p["text"]): p["id"] for p in retriever.passages}
        any_hit = all_hit = n = 0
        for ex in load_split(ds, "test"):
            gold = {index[(c["title"], c["paragraph_text"])] for c in ex["contexts"] if c["is_supporting"] in (True, "True")}
            if not gold:
                continue
            got = {p["id"] for p in retriever.retrieve(ex["question"], k=MAX_CTX)}
            any_hit += bool(gold & got)
            all_hit += gold <= got
            n += 1
        print(f"{ds:18}{any_hit / n:>15.3f}{all_hit / n:>15.3f}")


if __name__ == "__main__":
    main()
