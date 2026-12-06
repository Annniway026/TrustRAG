"""Build Adaptive-RAG silver labels from complete dev baseline runs; optionally merge binary data."""

import argparse
import json
from contextlib import closing
from pathlib import Path

from trustrag.data import read_questions
from trustrag.evaluation import comparison_key, is_exact
from trustrag.experiment import load_runs, open_existing
from scripts.preparation import sha256

STRATEGIES = {"no-retrieval": "A", "single-step": "B", "multi-step": "C"}


def silver_rows(runs):
    groups = {}
    identities = {}
    for _, manifest, rows in runs:
        system = manifest["settings"]["system"]
        if system not in STRATEGIES:
            continue
        if not manifest["split"].startswith("dev-"):
            raise ValueError("Classifier silver data must come from dev, never pilot/final.")
        identity = comparison_key(manifest)
        dataset = manifest["dataset"]
        if dataset in identities and identities[dataset] != identity:
            raise ValueError("Ambiguous baseline configurations for one dataset; use matching runs only.")
        identities[dataset] = identity
        group = groups.setdefault(identity, {})
        if system in group:
            raise ValueError("Ambiguous baseline runs; supply a fresh router-train database.")
        if len(rows) != len(manifest["questions"]) or any(row["error"] for row in rows):
            raise ValueError("Complete all baseline predictions without errors before labeling.")
        group[system] = (manifest, {row["id"]: row for row in rows})
    output = []
    for group in groups.values():
        if set(group) != set(STRATEGIES):
            raise ValueError("Silver labeling requires all three retrieval strategies on the same questions.")
        manifest, questions = group["no-retrieval"]
        if any(set(rows) != set(questions) for _, rows in group.values()):
            raise ValueError("Baseline question IDs differ.")
        for qid, row in questions.items():
            # Upstream assigns C, then B, then A: cheapest correct route wins.
            correct = [STRATEGIES[s] for s in STRATEGIES if is_exact(group[s][1][qid]["answer"], row["answers"])]
            if correct:
                output.append({"id": qid, "question": row["question"], "answer": correct[0],
                               "dataset_name": manifest["dataset"], "source": "silver"})
    if not output:
        raise ValueError("No correctly answered dev examples; cannot train a silver classifier.")
    return output


def merge_binary(silver, binary, heldout):
    key = lambda text: " ".join(text.casefold().split())
    forbidden = {key(q.question) for q in heldout}
    if any(key(row["question"]) in forbidden for row in silver):
        raise ValueError("Silver/final question overlap.")
    ids = {(r["dataset_name"], r["id"]) for r in silver}
    texts = {key(r["question"]) for r in silver}
    counts, merged = {}, []
    for row in binary:
        dataset = row["dataset_name"]
        if dataset == "trivia":
            dataset = "triviaqa"
        expected = "B" if dataset in ("squad", "nq", "triviaqa") else "C"
        if dataset not in ("squad", "nq", "triviaqa", "hotpotqa", "musique", "2wikimultihopqa") or row["answer"] != expected:
            raise ValueError("Binary labels must use B for single-hop datasets and C for multi-hop datasets.")
        text = key(row["question"])
        if text in texts or text in forbidden or (dataset, row["id"]) in ids or counts.get(dataset, 0) >= 400:
            continue
        merged.append({**row, "dataset_name": dataset, "source": "binary"})
        counts[dataset] = counts.get(dataset, 0) + 1
        texts.add(text)
    return merged + silver


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/experiment-adaptive-rag/router-train"))
    cli.add_argument("--data-root", type=Path, default=Path("data/experiment"))
    cli.add_argument("--binary", type=Path, help="Official binary train JSON array, from raw TRAIN splits only")
    cli.add_argument("--output", type=Path, default=Path("data/classifier/train.json"))
    args = cli.parse_args()
    paths = sorted(args.root.glob("*/results.db"))
    if not paths:
        cli.error("No baseline databases; run the router-train phase first")
    runs = []
    for path in paths:
        with closing(open_existing(path)) as conn:
            runs.extend(load_runs(conn, []))
    heldout = [q for path in args.data_root.glob("*-final.jsonl") for q in read_questions(path)]
    if not heldout:
        cli.error("Final question files are required for leakage checks")
    silver = silver_rows(runs)
    binary = json.loads(args.binary.read_text(encoding="utf-8")) if args.binary else []
    rows = merge_binary(silver, binary, heldout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {"recipe": "binary+silver" if binary else "silver-only", "count": len(rows),
                "sources": {str(p): sha256(p) for p in paths},
                "heldout": {str(p): sha256(p) for p in args.data_root.glob("*-final.jsonl")},
                "binary_sha256": sha256(args.binary) if args.binary else None,
                "train_sha256": sha256(args.output)}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
