import json
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.analyze_experiment import bootstrap, calibration
from scripts.prepare_experiment import audit_splits, pooled_corpus
from scripts.preparation import sha256
from scripts.run_experiment import build_plan, main as run_main
from trustrag.data import Retriever, build_index


class ExperimentWorkflowTests(unittest.TestCase):
    def test_pool_includes_distractors_deduplicates_and_ignores_gold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, corpus = root / "raw.jsonl", root / "corpus.jsonl"
            source.write_text(json.dumps({"contexts": [
                {"title": "A", "paragraph_text": "Alpha evidence", "is_supporting": True},
                {"title": "B", "paragraph_text": "Beta distractor", "is_supporting": False},
                {"title": "A", "paragraph_text": "Alpha evidence", "is_supporting": False}]}), encoding="utf-8")
            self.assertEqual(pooled_corpus([source], corpus), 2)
            self.assertNotIn("is_supporting", corpus.read_text())
            index = root / "index.db"
            build_index([corpus], index)
            retriever = Retriever(index)
            try:
                self.assertEqual(retriever.search("Beta", 3)[0].title, "B")
            finally:
                retriever.close()

    def test_audit_rejects_same_question_text_under_different_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, key in (("dev", "a"), ("pilot", "a"), ("final", "b")):
                (root / f"nq-{split}.jsonl").write_text(json.dumps({"id": key, "question": " SAME question? ", "answers": ["yes"]}))
            with self.assertRaisesRegex(ValueError, "leakage"):
                audit_splits(root, "nq")

    def test_plan_audits_tampering_and_counts_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, key in (("dev", "a"), ("pilot", "a"), ("final", "b")):
                (root / f"nq-{split}.jsonl").write_text(json.dumps({"id": key, "question": key + " question?", "answers": ["yes"]}))
            corpus = root / "corpus.jsonl"
            corpus.write_text(json.dumps({"id": "p", "title": "", "text": "question evidence"}))
            index = root / "index.db"
            build_index([corpus], index)
            r = Retriever(index)
            info = {"path": str(index), "id": r.id, "passages": r.passage_count,
                    "provenance": {"sources": {str(corpus): sha256(corpus)}}}
            r.close()
            manifest = {"mode": "pooled-reduced", "setting": "test", "datasets": {
                "nq": {"splits": audit_splits(root, "nq"), "index": info}}}
            (root / "manifest.json").write_text(json.dumps(manifest))
            classifier = root / "classifier"
            classifier.mkdir()
            (classifier / "model.safetensors").write_bytes(b"fixture")
            config = {"data_root": str(root), "output_root": str(root / "runs"), "datasets": ["nq"], "seed": 42,
                      "model": {"model": "fixture"}, "retrieval": {},
                      "adaptive": {"classifier-checkpoint": str(classifier)}, "phases": {
                          "pilot": {"split": "pilot", "systems": ["single-step", "trustrag"], "k": [0, 1, 2], "threshold": [0.4, 0.5, 0.6]}}}
            plan = build_plan(config, "pilot")
            self.assertEqual(plan[0]["executions"], 10)
            config["phases"]["final"] = config["phases"]["pilot"] | {"split": "final", "threshold": [0.5]}
            config["phases"]["ablation"] = config["phases"]["final"] | {"sample": 1, "systems": ["trustrag"], "k": [0, 2]}
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            argv = ["run_experiment", "--config", str(config_path), "--phase", "final", "--freeze"]
            with patch("sys.argv", argv), patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(run_main(), 0)
            # The ablation phase shares the final freeze but selects its own questions.
            ablation = ["run_experiment", "--config", str(config_path), "--phase", "ablation", "--execute"]
            with patch("sys.argv", ablation), patch("sys.stdout", new_callable=io.StringIO),                     patch("subprocess.Popen", side_effect=RuntimeError("launched")):
                with self.assertRaisesRegex(RuntimeError, "launched"):
                    run_main()
            config["model"]["model"] = "changed-checkpoint"
            config_path.write_text(json.dumps(config))
            with patch("sys.argv", argv[:-1] + ["--execute"]):
                with self.assertRaisesRegex(ValueError, "matching --freeze"):
                    run_main()
            with patch("sys.argv", ablation):
                with self.assertRaisesRegex(ValueError, "matching --freeze"):
                    run_main()
            corpus.write_text("tampered")
            with self.assertRaisesRegex(ValueError, "Corpus changed"):
                build_plan(config, "pilot")

    def test_calibration_and_bootstrap(self):
        self.assertEqual(bootstrap([1.0, 1.0], 100)["ci_low"], 1.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            path.write_text("score,human_supported\n0.9,1\n0.8,0\n0.1,0\n0.2,1\n0.7,\n")
            row = calibration([path], [0.5])[0]
            self.assertEqual((row["tp"], row["fp"], row["fn"], row["tn"]), (1, 1, 1, 1))
            self.assertEqual(row["agreement"], 0.5)


if __name__ == "__main__":
    unittest.main()
