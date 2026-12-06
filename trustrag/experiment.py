"""Freeze experiment inputs and checkpoint every question in SQLite."""

import hashlib
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from .models import ModelError
from .pipeline import Trace, run


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def source_version():
    root = Path(__file__).parent
    sources = sorted(root.glob("*.py")) + sorted((root / "prompts").rglob("*.json"))
    return fingerprint({path.relative_to(root).as_posix(): path.read_text(encoding="utf-8") for path in sources})


def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, manifest TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS results (
                run_id TEXT NOT NULL, question_id TEXT NOT NULL, status TEXT NOT NULL,
                payload TEXT NOT NULL, PRIMARY KEY (run_id, question_id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS faithfulness (
                input_id TEXT NOT NULL, judge_id TEXT NOT NULL, score REAL NOT NULL,
                PRIMARY KEY (input_id, judge_id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS failed_attempts (
                id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, question_id TEXT NOT NULL, payload TEXT NOT NULL
            )
        """)
    return conn


def open_existing(path):
    if not path.is_file():
        raise ValueError(f"No experiment database at {path}")
    return connect(path)


def execute(conn, dataset, split, questions, settings, model, verifier, retriever, metadata, retry_errors, router=None):
    manifest = {
        "dataset": dataset,
        "split": split,
        "settings": asdict(settings),
        "questions": [item.id for item in questions],
        "questions_sha256": fingerprint([asdict(item) for item in questions]),
        "index": {"id": retriever.id, "source": retriever.source, "count": retriever.passage_count} if retriever else None,
        **metadata,
    }
    run_id = fingerprint(manifest)
    with conn:
        conn.execute("INSERT OR IGNORE INTO runs VALUES (?, ?)", (run_id, encode(manifest)))
    statuses = {"ok": 0, "error": 0}
    for item in questions:
        with conn:
            # Hold the write lock through the question so concurrent resumes cannot run it twice.
            conn.execute("BEGIN IMMEDIATE")
            previous = conn.execute(
                "SELECT status FROM results WHERE run_id = ? AND question_id = ?", (run_id, item.id)
            ).fetchone()
            if previous and (previous["status"] == "ok" or not retry_errors):
                statuses[previous["status"]] += 1
                continue
            trace = Trace()
            start = perf_counter()
            error = None
            try:
                run(item.question, settings, retriever, model, verifier, trace, router)
            except (ModelError, RuntimeError, ValueError) as failure:
                error = f"{type(failure).__name__}: {failure}"
            elapsed_ms = (perf_counter() - start) * 1000
            status = "error" if error else "ok"
            result = {**asdict(item), **trace.record(), "elapsed_ms": elapsed_ms, "error": error}
            payload = encode(result)
            if error:
                conn.execute(
                    "INSERT INTO failed_attempts (run_id, question_id, payload) VALUES (?, ?, ?)",
                    (run_id, item.id, payload),
                )
            conn.execute("INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?)", (run_id, item.id, status, payload))
            statuses[status] += 1
    return {"run_id": run_id, "system": settings.system, "k": settings.k, **statuses}


def load_runs(conn, ids):
    manifests = {row["id"]: json.loads(row["manifest"]) for row in conn.execute("SELECT * FROM runs ORDER BY id")}
    missing = set(ids) - manifests.keys()
    if missing:
        raise ValueError("Unknown run IDs: " + ", ".join(sorted(missing)))
    for run_id in dict.fromkeys(ids or manifests):
        rows = conn.execute("SELECT payload FROM results WHERE run_id = ? ORDER BY question_id", (run_id,))
        yield run_id, manifests[run_id], [json.loads(row[0]) for row in rows]


def faithfulness_input(row):
    return {"user_input": row["question"], "response": row["answer"],
            "retrieved_contexts": [context["text"] for context in row["contexts"]]}
