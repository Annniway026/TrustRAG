"""Shared helpers for reproducible benchmark preparation and input checksums."""

import hashlib
import json
import random
import tarfile
from dataclasses import asdict

from trustrag.data import DATASETS, read_questions


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def question_key(question):
    return " ".join(question.question.casefold().split())


def prepare_questions(archive, root, seed, sample):
    summary = {}
    with tarfile.open(archive) as bundle:
        for dataset in DATASETS:
            upstream = "trivia" if dataset == "triviaqa" else dataset
            splits = {}
            for split, filename in (("dev", "dev_500_subsampled.jsonl"), ("final", "test_subsampled.jsonl")):
                member = bundle.getmember(f"./processed_data/{upstream}/{filename}")
                path = root / "processed_data" / dataset / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                # Copy only known files, without extracting arbitrary archive paths.
                with bundle.extractfile(member) as source:
                    path.write_bytes(source.read())
                splits[split] = read_questions(path)
            dev_ids = {q.id for q in splits["dev"]}
            dev_texts = {question_key(q) for q in splits["dev"]}
            final = [q for q in splits["final"] if q.id not in dev_ids and question_key(q) not in dev_texts]
            if not final:
                raise ValueError(f"{dataset}: no disjoint final questions")
            pilot = random.Random(seed).sample(splits["dev"], min(sample, len(splits["dev"])))
            paths = {}
            for name, rows in (("dev", splits["dev"]), ("pilot", pilot), ("final", final)):
                path = root / f"{dataset}-{name}.jsonl"
                write_rows(path, (asdict(q) for q in rows))
                paths[name] = {"path": path.as_posix(), "count": len(rows), "sha256": sha256(path)}
            summary[dataset] = {"splits": paths, "excluded_final_overlap": len(splits["final"]) - len(final)}
    return summary
