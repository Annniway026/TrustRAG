"""Build an index, run a matrix, and evaluate saved results."""

import argparse
import json
import random
import sqlite3
import sys
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

from .data import CORPUS_FORMATS, DATASETS, Retriever, build_index, read_questions
from .demo import PASSAGES, QUESTIONS, DemoModel, DemoRouter, DemoVerifier
from .evaluation import build_report
from .experiment import connect, encode, execute, load_runs, open_existing, source_version
from .models import CLAIM_CONVERSION_VERSION, ChatModel, ModelError, MiniCheckVerifier
from .pipeline import SYSTEMS, VERIFYING, Settings


def emit(payload):
    print(json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False))


def parser():
    cli = argparse.ArgumentParser(prog="python -m trustrag")
    commands = cli.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Build a BM25 index from corpus JSONL or DPR TSV.")
    index.add_argument("--corpus", type=Path, nargs="+", required=True)
    index.add_argument("--corpus-format", choices=CORPUS_FORMATS, default="passages")
    index.add_argument("--output", type=Path, required=True)

    normalize = commands.add_parser("normalize", help="Normalize an upstream questions JSONL export.")
    normalize.add_argument("--input", type=Path, required=True)
    normalize.add_argument("--output", type=Path, required=True)

    run = commands.add_parser("run", help="Run one dataset across configurations and resume from the database.")
    run.add_argument("--dataset", choices=DATASETS, required=True)
    run.add_argument("--split", required=True)
    run.add_argument("--questions", type=Path, required=True)
    run.add_argument("--index", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS[:5]))
    run.add_argument("--k", nargs="+", type=int, default=[1])
    run.add_argument("--threshold", nargs="+", type=float, default=[0.5])
    run.add_argument("--top-k", type=int, default=15)
    run.add_argument("--multi-top-k", type=int, default=6)
    run.add_argument("--max-paragraphs", type=int, default=15)
    run.add_argument("--classifier-checkpoint", type=Path, default=Path(".checkpoints/adaptive-classifier"))
    run.add_argument("--max-hops", type=int, default=10)
    run.add_argument("--context-chars", type=int, default=18000)
    run.add_argument("--sample", type=int)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    run.add_argument("--model", required=True)
    run.add_argument("--model-version")
    run.add_argument("--backend", choices=("chat-completions", "flan-t5"), default="chat-completions")
    run.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    run.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="auto")
    run.add_argument("--max-input-tokens", type=int, default=6000)
    run.add_argument("--max-tokens", type=int, default=350)
    run.add_argument("--timeout", type=float, default=120)
    run.add_argument("--minicheck", default="flan-t5-large")
    run.add_argument("--cache-dir", type=Path, default=Path(".checkpoints"))
    run.add_argument("--retry-errors", action="store_true")

    demo = commands.add_parser("demo", help="Run the complete matrix on a deterministic offline fixture.")
    demo.add_argument("--output", type=Path, default=Path("runs/demo.db"))

    for name in ("report", "export", "faithfulness"):
        command = commands.add_parser(name)
        command.add_argument("--db", type=Path, required=True)
        command.add_argument("--run-id", nargs="+", default=[])
        if name == "report":
            command.add_argument("--judge-id")
        elif name == "export":
            command.add_argument("--output", type=Path, required=True)
        else:
            command.add_argument("--base-url", required=True)
            command.add_argument("--model", required=True)
            command.add_argument("--model-version")
    return cli


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(encode(row) + "\n")


def validate_base_url(url):
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("Use an HTTP(S) API base URL without credentials, query parameters or a fragment.")


def validate_run(args):
    if any(value <= 0 for value in (args.top_k, args.multi_top_k, args.max_paragraphs, args.max_hops, args.context_chars, args.max_tokens, args.timeout, args.max_input_tokens)):
        raise ValueError("top-k, max-hops, context-chars, max-tokens and timeout must be positive.")
    if any(k < 0 for k in args.k):
        raise ValueError("Correction budgets must be nonnegative.")
    if any(not 0 <= value <= 1 for value in args.threshold):
        raise ValueError("Support thresholds must lie between zero and one.")
    if args.sample is not None and args.sample <= 0:
        raise ValueError("Sample size must be positive.")
    if args.index is None and set(args.systems) != {"no-retrieval"}:
        raise ValueError("Provide a corpus --index for runs that use retrieval.")
    validate_base_url(args.base_url)


def settings_grid(systems, budgets, thresholds, top_k, max_hops, context_chars, multi_top_k=6, max_paragraphs=15):
    for system in dict.fromkeys(systems):
        active_budgets = dict.fromkeys(budgets) if system in VERIFYING else [0]
        active_thresholds = dict.fromkeys(thresholds) if system in VERIFYING else [0.0]
        for k in active_budgets:
            for threshold in active_thresholds:
                yield Settings(system, top_k, max_hops, context_chars, k, threshold, multi_top_k, max_paragraphs)


def run_matrix(args):
    validate_run(args)
    from .adaptive import ComplexityClassifier, checkpoint_digest
    adaptive = bool(set(args.systems) & {"adaptive", "trustrag"})
    # Fail before loading the large generator if training has not been completed.
    if adaptive:
        checkpoint_digest(args.classifier_checkpoint)
    questions = read_questions(args.questions)
    if args.sample is not None and args.sample < len(questions):
        selection = set(random.Random(args.seed).sample(range(len(questions)), args.sample))
        questions = [question for index, question in enumerate(questions) if index in selection]
    if args.backend == "flan-t5":
        from .flan_t5 import FlanT5Model
        model = FlanT5Model(args.model, args.model_version, args.cache_dir, args.max_tokens,
                            args.max_input_tokens, args.device, args.dtype, args.dataset)
        model.metadata.update(prompt_version="adaptive-rag-official-fewshot-v1",
                              qa_output_limit=200, sentence_splitter="spacy-en_core_web_sm")
    else:
        model = ChatModel(args.base_url, args.model, args.timeout, args.max_tokens)
    uses_verifier = bool(set(args.systems) & VERIFYING)
    router = ComplexityClassifier(args.classifier_checkpoint, args.device) if adaptive else None
    verifier = MiniCheckVerifier(args.minicheck, args.cache_dir) if uses_verifier else None
    metadata = {
        "backend": args.backend, "model": args.model, "model_version": args.model_version,
        "max_tokens": args.max_tokens,
        "code_sha256": source_version(), "sample_seed": args.seed, "sample_requested": args.sample,
        "router": "classifier",
        "router_decoding": "question-only-ABC-greedy",
        "classifier": router.metadata if router else (
            {"checkpoint_sha256": checkpoint_digest(args.classifier_checkpoint), "protocol": "question-only-ABC-v1", "max_input_tokens": 384}
            if args.classifier_checkpoint.is_dir() else None),
    }
    if args.backend == "flan-t5":
        metadata.update(model.metadata)
    else:
        metadata.update(base_url=args.base_url.rstrip("/"), timeout=args.timeout,
                        claim_conversion_version=CLAIM_CONVERSION_VERSION)
    results = []
    with ExitStack() as stack:
        conn = stack.enter_context(closing(connect(args.output)))
        retriever = stack.enter_context(closing(Retriever(args.index))) if args.index else None
        for settings in settings_grid(args.systems, args.k, args.threshold, args.top_k, args.max_hops, args.context_chars, args.multi_top_k, args.max_paragraphs):
            run_metadata = metadata | {"minicheck": args.minicheck if settings.system in VERIFYING else None}
            result = execute(conn, args.dataset, args.split, questions, settings, model, verifier,
                             retriever, run_metadata, args.retry_errors, router)
            results.append(result)
            print(f"{result['system']} K={result['k']}: {result['ok']} completed, {result['error']} failed", file=sys.stderr)
    emit(results)
    return int(any(item["error"] for item in results))


def run_demo(output):
    directory = output.parent / "demo-fixture"
    prefix = output.stem
    questions_file = directory / f"{prefix}-questions.jsonl"
    corpus_file = directory / f"{prefix}-corpus.jsonl"
    index_file = directory / f"{prefix}-index.db"
    if not questions_file.exists():
        write_jsonl(questions_file, QUESTIONS)
    if not corpus_file.exists():
        write_jsonl(corpus_file, PASSAGES)
    if not index_file.exists():
        build_index([corpus_file], index_file)
    questions = read_questions(questions_file)
    with closing(connect(output)) as conn, closing(Retriever(index_file)) as retriever:
        results = [
            execute(conn, "demo", "fixture", questions, settings, DemoModel(), DemoVerifier(), retriever,
                    {"backend": "fixture", "code_sha256": source_version()}, False, DemoRouter())
            for settings in settings_grid(SYSTEMS, [0, 1, 2], [0.5], 2, 2, 2500)
        ]
        runs = list(load_runs(conn, [result["run_id"] for result in results]))
        report = build_report(runs, {})
    emit({"database": str(output), "runs": results, **report})
    return int(any(item["error"] for item in results))


def saved_results(args):
    with closing(open_existing(args.db)) as conn:
        if args.command == "faithfulness":
            from .ragas_eval import score_runs
            validate_base_url(args.base_url)
            emit(score_runs(conn, args.run_id, args.base_url, args.model, args.model_version))
            return 0
        runs = list(load_runs(conn, args.run_id))
        if args.command == "export":
            rows = (
                {"run_id": key, "dataset": manifest["dataset"], "split": manifest["split"],
                 "settings": manifest["settings"], **row}
                for key, manifest, results in runs
                for row in results
            )
            write_jsonl(args.output, rows)
        else:
            faith = {}
            if args.judge_id:
                exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'judges'"
                ).fetchone()
                judge = conn.execute("SELECT metadata FROM judges WHERE id = ?", (args.judge_id,)).fetchone() if exists else None
                if not judge:
                    raise ValueError("Unknown RAGAS judge ID.")
                faith = dict(conn.execute(
                    "SELECT input_id, score FROM faithfulness WHERE judge_id = ?", (args.judge_id,)
                ).fetchall())
            report = build_report(runs, faith)
            if args.judge_id:
                report["judge_id"] = args.judge_id
                report["judge"] = json.loads(judge[0])
            emit(report)
    return 0


def main():
    args = parser().parse_args()
    try:
        if args.command == "index":
            count = build_index(args.corpus, args.output, args.corpus_format)
            print(f"Indexed {count} passages into {args.output}")
        elif args.command == "normalize":
            questions = read_questions(args.input)
            write_jsonl(args.output, (asdict(question) for question in questions))
            print(f"Normalized {len(questions)} questions into {args.output}")
        elif args.command == "run":
            return run_matrix(args)
        elif args.command == "demo":
            return run_demo(args.output)
        else:
            return saved_results(args)
    except (OSError, ValueError, KeyError, ModelError, sqlite3.Error) as error:
        print(f"TrustRAG: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
