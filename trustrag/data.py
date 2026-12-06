"""Read evaluation questions and build a separate, shared BM25 corpus."""

import bz2
import csv
import gzip
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

DATASETS = ("squad", "nq", "triviaqa", "musique", "hotpotqa", "2wikimultihopqa")
CORPUS_FORMATS = ("passages", "hotpotqa", "2wikimultihopqa", "musique")
STOP_WORDS = frozenset("a an the is was are were who what which where when how of to in on and for by did does do".split())


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    answers: tuple[str, ...]


def open_text(path):
    path = Path(path)
    opener = {".gz": gzip.open, ".bz2": bz2.open}.get(path.suffix, open)
    return opener(path, "rt", encoding="utf-8-sig", newline="")


def read_jsonl(path):
    with open_text(path) as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            yield row


def upstream_answers(row):
    for answer in row["answers_objects"]:
        spans = answer.get("spans", [])
        if spans:
            yield from spans
        else:
            value = answer.get("number") or answer.get("date")
            if isinstance(value, dict):
                value = " ".join(str(value[key]) for key in ("day", "month", "year") if value.get(key))
            if value:
                yield str(value)


def read_questions(path):
    questions = []
    seen = set()
    for row in read_jsonl(path):
        key = row.get("id", row.get("question_id"))
        question = row.get("question", row.get("question_text"))
        aliases = row.get("answers")
        if aliases is None and "answers_objects" in row:
            aliases = list(upstream_answers(row))
        if not isinstance(key, (str, int)) or not str(key).strip() or isinstance(key, bool):
            raise ValueError(f"{path}: expected a nonempty id or question_id")
        key = str(key)
        if key in seen:
            raise ValueError(f"{path}: duplicate question ID {key}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{path}: {key} has a blank or invalid question")
        if not isinstance(aliases, list) or not aliases or not all(isinstance(a, str) and a.strip() for a in aliases):
            raise ValueError(f"{path}: {key} needs a nonempty list of answer strings")
        seen.add(key)
        questions.append(Question(key, question.strip(), tuple(dict.fromkeys(a.strip() for a in aliases))))
    if not questions:
        raise ValueError(f"{path} contains no questions")
    return questions


def corpus_rows(path):
    suffixes = path.suffixes
    if ".tsv" in suffixes:
        csv.field_size_limit(10_000_000)
        with open_text(path) as source:
            yield from csv.DictReader(source, delimiter="\t")
    else:
        yield from read_jsonl(path)


def passage_rows(path):
    for number, row in enumerate(corpus_rows(path), 1):
        key = row.get("id")
        title = row.get("title", "")
        text = row.get("text")
        if not isinstance(key, (str, int)) or not str(key).strip() or isinstance(key, bool):
            raise ValueError(f"{path}: corpus row {number} needs an id")
        if not isinstance(title, str) or not isinstance(text, str) or not text.strip():
            raise ValueError(f"{path}: corpus row {number} needs a title string and nonempty text")
        yield str(key), title.strip(), text.strip()


def raw_passages(path, corpus_format):
    if corpus_format == "hotpotqa":
        shards = sorted(path.rglob("wiki_*.bz2")) if path.is_dir() else [path]
        if not shards:
            raise ValueError(f"No wiki_*.bz2 shards under {path}")
        for shard in shards:
            for row in read_jsonl(shard):
                yield row["title"], " ".join(sentence.strip() for sentence in row["text"])
    elif corpus_format == "2wikimultihopqa":
        with open_text(path) as source:
            for row in json.load(source):
                for title, sentences in row["context"]:
                    yield title, " ".join(sentences)
    else:
        for row in read_jsonl(path):
            for passage in row["paragraphs"]:
                yield passage["title"], passage["paragraph_text"]


def index_rows(sources, corpus_format):
    for path in sources:
        if corpus_format == "passages":
            yield from passage_rows(path)
            continue
        for title, text in raw_passages(path, corpus_format):
            title, text = title.strip(), text.strip()
            if text:
                stable_id = hashlib.sha256(json.dumps([title, text], ensure_ascii=False).encode()).hexdigest()
                yield stable_id, title, text


def build_index(sources: list[Path], target: Path, corpus_format="passages"):
    if target.exists():
        raise ValueError(f"Index {target} already exists. Choose a new index path.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        staging = Path(directory) / "index.db"
        with closing(sqlite3.connect(staging)) as conn, conn:
            conn.execute("CREATE TABLE passages (id TEXT NOT NULL UNIQUE, title TEXT NOT NULL, text TEXT NOT NULL)")
            conn.execute("""
                CREATE VIRTUAL TABLE passage_search USING fts5(
                    title, text, content='passages', content_rowid='rowid', tokenize='unicode61'
                )
            """)
            insert = "INSERT INTO passages VALUES (?, ?, ?)"
            if corpus_format != "passages":
                insert += " ON CONFLICT(id) DO NOTHING"
            cursor = conn.executemany(insert, index_rows(sources, corpus_format))
            count = cursor.rowcount
            cursor.close()
            if not count:
                raise ValueError("The corpus sources contain no passages.")
            conn.execute("INSERT INTO passage_search(passage_search) VALUES ('rebuild')")
            conn.execute("CREATE TABLE index_info (id TEXT NOT NULL, source TEXT NOT NULL, passages INTEGER NOT NULL)")
            provenance = json.dumps({"format": corpus_format, "paths": [str(path.resolve()) for path in sources]})
            conn.execute("INSERT INTO index_info VALUES (?, ?, ?)", (uuid4().hex, provenance, count))
        staging.rename(target)
    return count


class Retriever:
    def __init__(self, path: Path):
        self.connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            self.id, self.source, self.passage_count = self.connection.execute(
                "SELECT id, source, passages FROM index_info"
            ).fetchone()
        except (sqlite3.Error, TypeError):
            self.close()
            raise ValueError(f"{path} is not a TrustRAG index") from None

    def close(self):
        self.connection.close()

    def search(self, query, top_k):
        tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))
        terms = [token for token in tokens if token not in STOP_WORDS] or tokens
        if not terms:
            return []
        expression = " OR ".join(f'"{token}"' for token in terms[:40])
        rows = self.connection.execute("""
            SELECT passages.id, passages.title, passages.text
            FROM passage_search JOIN passages ON passages.rowid = passage_search.rowid
            WHERE passage_search MATCH ?
            ORDER BY bm25(passage_search, 2.0, 1.0), passage_search.rowid
            LIMIT ?
        """, (expression, top_k))
        return [Passage(*row) for row in rows]
