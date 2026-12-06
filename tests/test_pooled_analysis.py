import csv
import io
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from scripts.pooled_analysis import load, main as pooled_main, round0_decision
from trustrag.__main__ import settings_grid, write_jsonl
from trustrag.data import Retriever, build_index, read_questions
from trustrag.demo import PASSAGES, QUESTIONS, DemoModel, DemoRouter, DemoVerifier
from trustrag.experiment import connect, execute, load_runs
from trustrag.pipeline import SYSTEMS, VERIFYING


def run_phase(db, dataset, questions, systems, budgets, index):
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(db)) as conn, closing(Retriever(index)) as retriever:
        for settings in settings_grid(systems, budgets, [0.5], 2, 2, 2500):
            execute(conn, dataset, "final-pooled-reduced", questions, settings, DemoModel(), DemoVerifier(),
                    retriever, {"backend": "fixture"}, False, DemoRouter())


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class PooledAnalysisTests(unittest.TestCase):
    def test_pool_rejects_duplicate_and_incompatible_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "q.jsonl", QUESTIONS)
            write_jsonl(root / "c.jsonl", PASSAGES)
            build_index([root / "c.jsonl"], root / "index.db")
            db = root / "final/squad/results.db"
            run_phase(db, "squad", read_questions(root / "q.jsonl"), ["trustrag"], [1], root / "index.db")
            with closing(connect(db)) as conn:
                original = list(load_runs(conn, []))[0]
            run_id, manifest, rows = original
            for changes, message in [({}, "Several runs"), ({"model": "other"}, "Incompatible"),
                                     ({"code_sha256": "other"}, "Incompatible"),
                                     ({"settings": {**manifest["settings"], "threshold": 0.6}}, "Incompatible")]:
                with self.subTest(changes=changes), patch("scripts.pooled_analysis.load_runs", return_value=[
                        original, ("other", {**manifest, **changes}, rows)]):
                    with self.assertRaisesRegex(ValueError, message):
                        load(root, "final")
            shared = {}
            load(root, "final", shared)
            # Simulate ablation with the same paths but a different model revision.
            with patch("scripts.pooled_analysis.load_runs", return_value=[
                    (run_id, {**manifest, "model_version": "other"}, rows)]):
                with self.assertRaisesRegex(ValueError, "final/ablation"):
                    load(root, "final", shared)

    def test_pooled_tables_and_derived_k0_matches_real_k0(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "q.jsonl", QUESTIONS)
            write_jsonl(root / "c.jsonl", PASSAGES)
            build_index([root / "c.jsonl"], root / "index.db")
            questions = read_questions(root / "q.jsonl")
            for dataset in ("squad", "hotpotqa"):
                run_phase(root / "runs/final" / dataset / "results.db", dataset, questions, SYSTEMS, [1],
                          root / "index.db")
                run_phase(root / "runs/ablation" / dataset / "results.db", dataset, questions[:2],
                          sorted(VERIFYING), [0, 2], root / "index.db")
            with patch("sys.argv", ["pooled", "--root", str(root / "runs"), "--iterations", "50"]), \
                    patch("sys.stdout", new_callable=io.StringIO):
                pooled_main()
            out = root / "runs/pooled"
            summary = read(out / "summary.csv")
            self.assertEqual({r["category"] for r in summary}, {"single-hop", "multi-hop", "all"})
            self.assertEqual(len([r for r in summary if r["category"] == "all"]), len(SYSTEMS))
            all_rows = {r["system"]: r for r in summary if r["category"] == "all"}
            self.assertEqual(int(all_rows["trustrag"]["n"]), 2 * len(questions))
            self.assertTrue(read(out / "paired-bootstrap.csv"))
            curve = read(out / "k-curve.csv")
            self.assertEqual({(r["system"], r["k"]) for r in curve if r["category"] == "all"},
                             {(s, str(k)) for s in VERIFYING for k in (0, 1, 2)})
            self.assertTrue(all(int(r["n"]) == 4 for r in curve if r["category"] == "all"))
            consistency = read(out / "k0-consistency.csv")
            self.assertEqual(len(consistency), 4)
            self.assertTrue(all(float(r["agreement"]) == 1.0 for r in consistency))
            self.assertIn("draft (no verifier)", {r["threshold"] for r in read(out / "threshold-sweep.csv")})


if __name__ == "__main__":
    unittest.main()


class Round0DecisionTests(unittest.TestCase):
    def test_condition_claims_do_not_gate_and_legacy_claims_do(self):
        def row(*claims):
            return {"draft": "Ann", "verifications": [{"claims": list(claims)}]}
        main = {"claim": "Ann won.", "role": "main", "score": 0.9}
        cond = {"claim": "Ann was born in 1990.", "role": "condition", "score": 0.1}
        legacy = {"claim": "Ann ran.", "score": 0.1}
        self.assertEqual(round0_decision(row(main, cond), 0.5), "Ann")
        self.assertIsNone(round0_decision(row(main, legacy), 0.5))
