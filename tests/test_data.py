import json
import tempfile
import unittest
from pathlib import Path

from trustrag.data import Retriever, build_index, read_questions


class UpstreamQuestionsTest(unittest.TestCase):
    def read(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            return read_questions(path)

    def test_actual_adaptive_rag_field_and_aliases(self):
        questions = self.read([{"question_id": "upstream-1", "question_text": "Capital of France?",
                               "answers_objects": [{"spans": ["Paris", "City of Paris"]}]}])
        self.assertEqual(questions[0].question, "Capital of France?")
        self.assertEqual(questions[0].answers, ("Paris", "City of Paris"))

    def test_normalized_questions_still_work(self):
        questions = self.read([{"id": "1", "question": "Capital of France?", "answers": ["Paris"]}])
        self.assertEqual(questions[0].id, "1")

    def test_duplicate_ids_are_rejected(self):
        row = {"id": "1", "question": "Question?", "answers": ["Answer"]}
        with self.assertRaisesRegex(ValueError, "duplicate question ID"):
            self.read([row, row])

    def test_index_is_closed_before_publish_and_searchable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            corpus.write_text(json.dumps({"id": "p1", "title": "France", "text": "Paris is the capital of France."}))
            index = root / "index.db"
            self.assertEqual(build_index([corpus], index), 1)
            retriever = Retriever(index)
            try:
                self.assertEqual(retriever.search("capital France", 3)[0].id, "p1")
            finally:
                retriever.close()
