"""Prepare all six benchmarks with audited shared corpora and disjoint splits."""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

from scripts.download_data import FILES, main as download_data
from scripts.preparation import prepare_questions, question_key, sha256, write_rows
from trustrag.data import Retriever, build_index, read_jsonl, read_questions


def audit_splits(root, dataset):
    splits = {s: read_questions(root / f"{dataset}-{s}.jsonl") for s in ("dev", "pilot", "final")}
    dev, pilot, final = (splits[s] for s in ("dev", "pilot", "final"))
    if {q.id for q in dev} & {q.id for q in final} or {question_key(q) for q in dev} & {question_key(q) for q in final}:
        raise ValueError(f"{dataset}: dev/final leakage")
    if not {q.id for q in pilot} <= {q.id for q in dev}:
        raise ValueError(f"{dataset}: pilot must be a subset of dev")
    return {s: {"path": (root / f"{dataset}-{s}.jsonl").as_posix(), "count": len(rows),
                "sha256": sha256(root / f"{dataset}-{s}.jsonl")} for s, rows in splits.items()}


def pooled_corpus(paths, target):
    # Deliberately read only text/title. Never inspect is_supporting, answers,
    # reasoning_steps, or the current question when selecting retrieval candidates.
    passages = {}
    for path in paths:
        for row in read_jsonl(path):
            for context in row.get("contexts", []):
                title = context.get("title", "").strip()
                text = context["paragraph_text"].strip()
                if text:
                    key = hashlib.sha256(json.dumps([title, text], ensure_ascii=False).encode()).hexdigest()
                    passages[key] = {"id": key, "title": title, "text": text}
    if not passages:
        raise ValueError(f"No contexts in {paths}")
    write_rows(target, (passages[key] for key in sorted(passages)))
    return len(passages)


def prepare(root, archive, sample=30, seed=42, full_spec=None):
    if sha256(archive) != FILES[0][2]:
        raise ValueError("Processed archive checksum differs from the pinned upstream release")
    root.mkdir(parents=True, exist_ok=True)
    prepare_questions(archive, root, seed, sample)
    mode = "full" if full_spec is not None else "pooled-reduced"
    manifest = {"schema_version": 1, "mode": mode, "seed": seed,
                "archive_sha256": sha256(archive),
                "setting": ("user-supplied complete corpus; completeness must be checked against upstream release"
                            if full_spec is not None else
                            "transductive shared pool of ALL dev/final candidate contexts; NOT official full-corpus evaluation"),
                "datasets": {}}
    groups = {"wiki": ("squad", "nq", "triviaqa"), "hotpotqa": ("hotpotqa",),
              "musique": ("musique",), "2wikimultihopqa": ("2wikimultihopqa",)}
    for group, datasets in groups.items():
        index = root / f"{group}.db"
        provenance_path = root / f"{group}-index.json"
        if full_spec is not None:
            spec = full_spec[group]
            sources = [Path(p) for p in spec["sources"]]
            fmt = spec["format"]
            if not spec.get("release"):
                raise ValueError(f"{group}: specify corpus release")
            files = [p for source in sources for p in (sorted(source.rglob("*")) if source.is_dir() else [source]) if p.is_file()]
            if not files:
                raise ValueError(f"{group}: missing corpus sources")
            provenance = {"mode": mode, "format": fmt, "release": spec["release"],
                          "sources": {p.as_posix(): sha256(p) for p in files}}
        else:
            sources = [root / f"{group}-corpus.jsonl"]
            paths = [root / "processed_data" / ds / filename for ds in datasets
                     for filename in ("dev_500_subsampled.jsonl", "test_subsampled.jsonl")]
            pooled_corpus(paths, sources[0])
            fmt = "passages"
            provenance = {"mode": mode, "format": fmt, "sources": {p.as_posix(): sha256(p) for p in sources}}
        if index.exists():
            previous = json.loads(provenance_path.read_text(encoding="utf-8"))["provenance"] if provenance_path.exists() else None
            def canonical(value):
                if value is None:
                    return None
                return value | {"sources": {str(Path(p).resolve()): digest for p, digest in value["sources"].items()}}
            if canonical(previous) != canonical(provenance):
                raise ValueError(f"Refusing to reuse {index} with mismatched provenance; use a fresh output directory")
        else:
            build_index(sources, index, fmt)
        with closing(Retriever(index)) as retriever:
            info = {"path": index.as_posix(), "id": retriever.id, "passages": retriever.passage_count,
                    "provenance": provenance}
            provenance_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
            for ds in datasets:
                splits = audit_splits(root, ds)
                diagnostics = [{"id": q.id, "retrieved": len(retriever.search(q.question, 3))}
                               for q in read_questions(root / f"{ds}-pilot.jsonl")]
                manifest["datasets"][ds] = {"splits": splits, "index": info,
                    "retrieval_diagnostic": {"questions": len(diagnostics),
                                             "nonempty": sum(d["retrieved"] > 0 for d in diagnostics)}}
        print(f"{group}: {info['passages']} passages; {', '.join(datasets)} ready", flush=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("data/experiment"))
    cli.add_argument("--archive", type=Path, default=Path("data/upstream/processed_data.tar.gz"))
    cli.add_argument("--sample", type=int, default=30)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--download", action="store_true")
    cli.add_argument("--full-corpora", type=Path, help="JSON mapping wiki/hotpotqa/musique/2wikimultihopqa to sources, format, release")
    args = cli.parse_args()
    if args.sample <= 0:
        cli.error("sample must be positive")
    if args.download:
        download_data()
    spec = json.loads(args.full_corpora.read_text(encoding="utf-8")) if args.full_corpora else None
    prepare(args.output, args.archive, args.sample, args.seed, spec)


if __name__ == "__main__":
    main()
