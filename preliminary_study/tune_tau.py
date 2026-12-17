"""Step 4: choose the verifier threshold tau on DEV.
For single/multi-step dev answers we check (claim vs. evidence) and compare the verifier's decision
with whether the answer is actually correct (Acc); tau = best balanced accuracy."""
import argparse
import json
from trustrag.claims import extract_claim
from trustrag.config import DATASETS, MODELS_DIR, RESULTS_DIR
from trustrag.metrics import score
from trustrag.retriever import BM25Retriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dataset", type=int, default=100)
    args = ap.parse_args()

    from trustrag.generator import Generator
    from trustrag.verifier import Verifier
    gen, verifier = Generator(), Verifier()

    probs, labels = [], []
    for ds in DATASETS:
        retriever = BM25Retriever(ds)
        lines = open(RESULTS_DIR / "dev" / f"{ds}_strategies.jsonl", encoding="utf-8").readlines()
        for line in lines[:args.per_dataset]:
            r = json.loads(line)
            for s in ("single_step", "multi_step"):
                passages = [retriever.passages[i] for i in r[s]["passage_ids"]]
                claim = extract_claim(gen, r["question"], r[s]["answer"])
                probs.append(verifier.prob(claim, passages))
                labels.append(score(r[s]["answer"], r["golds"])["acc"] > 0)

    pos, neg = sum(labels), len(labels) - sum(labels)
    best_tau, best_ba = 0.5, -1
    print("tau   balanced_acc")
    for tau in [i / 20 for i in range(2, 19)]:
        tpr = sum(p >= tau and l for p, l in zip(probs, labels)) / max(pos, 1)
        tnr = sum(p < tau and not l for p, l in zip(probs, labels)) / max(neg, 1)
        ba = (tpr + tnr) / 2
        print(f"{tau:.2f}  {ba:.3f}")
        if ba > best_ba:
            best_tau, best_ba = tau, ba
    MODELS_DIR.mkdir(exist_ok=True)
    json.dump({"tau": best_tau, "balanced_acc": best_ba}, open(MODELS_DIR / "tau.json", "w"))
    print("Best tau:", best_tau)


if __name__ == "__main__":
    main()
