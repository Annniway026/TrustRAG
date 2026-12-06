import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from contextlib import nullcontext

from scripts.prepare_classifier import merge_binary, silver_rows
from trustrag.adaptive import ComplexityClassifier, LABEL_ROUTES, PROMPTS, checkpoint_digest, demonstrations
from trustrag.flan_t5 import FlanT5Model
from trustrag.models import ModelError
from trustrag.data import Passage, Question
from trustrag.pipeline import Settings, Trace, factual_query, run


class AdaptiveTests(unittest.TestCase):
    def test_classifier_uses_raw_question_and_rejects_non_abc_output(self):
        router = ComplexityClassifier.__new__(ComplexityClassifier)
        router.device = "cpu"
        router.torch = Mock()
        router.torch.inference_mode.side_effect = nullcontext
        router.model = Mock()
        router.model.generate.return_value = [[1]]
        router.tokenizer = Mock(return_value={"input_ids": Mock()})
        router.tokenizer.decode.side_effect = ["A", "B", "C", "single"]
        self.assertEqual([router.route("  The question?  ") for _ in range(3)], ["direct", "single", "multi"])
        self.assertEqual(router.tokenizer.call_args.args, ("The question?",))
        self.assertEqual(router.tokenizer.call_args.kwargs["max_length"], 384)
        with self.assertRaisesRegex(ModelError, "invalid complexity"):
            router.route("Q?")

    def test_checkpoint_identity_changes_when_weights_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weights.bin").write_bytes(b"first")
            before = checkpoint_digest(root)
            (root / "weights.bin").write_bytes(b"second")
            self.assertNotEqual(before, checkpoint_digest(root))

    def test_prompt_fitting_preserves_test_evidence_and_reasoning(self):
        model = FlanT5Model.__new__(FlanT5Model)
        model.adaptive_dataset = "hotpotqa"
        model.max_input_tokens = 450
        model.tokenizer = Mock()
        model.tokenizer.encode.side_effect = list
        model.generate_prompt = Mock(return_value="So the answer is: Warsaw.")
        model.qa_generate("Birthplace?", ["UNIQUE EVIDENCE"], ["PREVIOUS REASONING"], "cot")
        prompt = model.generate_prompt.call_args.args[0]
        self.assertIn("UNIQUE EVIDENCE", prompt)
        self.assertIn("A: PREVIOUS REASONING", prompt)
        self.assertIn("Birthplace?", prompt)
        self.assertLess(len(prompt), 250)

    def test_adaptive_systems_refuse_to_run_without_classifier(self):
        for system in ("adaptive", "trustrag"):
            with self.assertRaisesRegex(ValueError, "classifier"):
                run("Q?", Settings(system, 15, 10, 5000, 0, .5), None, Mock(), None, Trace())

    def test_classifier_controls_adaptive_and_trustrag_without_generator_router(self):
        for system in ("adaptive", "trustrag"):
            router = Mock()
            router.route.return_value = "direct"
            model = Mock()
            model.answer.return_value = "Paris"
            model.claims.return_value = ["Paris is the capital of France."]
            trace = Trace()
            run("Capital of France?", Settings(system, 15, 10, 5000, 0, .5), None, model, None, trace, router)
            model.route.assert_not_called()
            router.route.assert_called_once()
            self.assertEqual(trace.route, "direct")
        self.assertEqual(LABEL_ROUTES, {"A": "direct", "B": "single", "C": "multi"})

    def test_ircot_retrieves_last_fact_even_without_new_passages_then_final_qa(self):
        retriever = Mock()
        retriever.search.return_value = [Passage("p", "Curie", "Marie Curie was born in Warsaw.")]
        model = Mock()
        model.reason.side_effect = ["Marie Curie was born in Warsaw.", "So Warsaw is relevant.", "So the answer is: Poland."]
        model.answer.return_value = "Poland"
        trace = Trace()
        run("Where was Curie born?", Settings("multi-step", 15, 10, 5000, 0, 0), retriever, model, None, trace)
        self.assertEqual([c.args for c in retriever.search.call_args_list],
                         [("Where was Curie born?", 6), ("Marie Curie was born in Warsaw.", 6), ("Marie Curie was born in Warsaw.", 6)])
        self.assertEqual(trace.retrieve_generate_steps, 3)
        self.assertEqual(trace.retrieval_stop, "answer_marker")
        self.assertEqual(len(trace.contexts), 1)
        model.answer.assert_called_once()
        self.assertEqual(trace.answer, "Poland")

    def test_ircot_budget_and_empty_generation_exit(self):
        for sentence, expected, count in [(None, "empty_reasoning", 1), ("A fact.", "max_sentences", 2)]:
            model, retriever, trace = Mock(), Mock(), Trace()
            model.reason.return_value = sentence
            retriever.search.return_value = []
            run("Q?", Settings("multi-step", 15, 2, 1000, 0, 0), retriever, model, None, trace)
            self.assertEqual(trace.retrieval_stop, expected)
            self.assertEqual(trace.calls["retrieve"], count)
            model.answer.assert_called_once()

    def test_factual_query_filters_conclusions_and_arithmetic(self):
        self.assertEqual(factual_query("Q", ["A fact.", "Therefore it follows.", "2 + 3 = 5"]), "A fact.")
        self.assertEqual(factual_query("Q", ["Thus, done."]), "Q")

    def test_official_prompt_assets_are_complete_and_ordered(self):
        manifest = json.loads((PROMPTS / "provenance.json").read_text())
        for name, metadata in manifest["files"].items():
            rows = json.loads((PROMPTS / name).read_text(encoding="utf-8"))
            self.assertEqual([r["qid"] for r in rows], metadata["qids"])
            self.assertEqual(len(rows), 15)
            self.assertTrue(all("Q:" in r["text"] and "A:" in r["text"] for r in rows))
        self.assertEqual(demonstrations("triviaqa", "cot"), demonstrations("trivia", "cot"))

    def test_silver_prefers_cheapest_exact_correct_and_excludes_all_wrong(self):
        manifest = {"dataset": "nq", "split": "dev-pooled-reduced", "questions": ["a", "b", "c", "d"],
                    "questions_sha256": "same", "backend": "fixture", "index": None, "code_sha256": "same"}
        settings = dict(top_k=15, max_hops=10, max_context_chars=5000)
        runs = []
        for system in ("no-retrieval", "single-step", "multi-step"):
            correct = {"no-retrieval": {"a"}, "single-step": {"a", "b"}, "multi-step": {"a", "b", "c"}}[system]
            rows = [dict(id=qid, question=qid, answers=["Paris"], answer="Paris" if qid in correct else "wrong", error=None)
                    for qid in manifest["questions"]]
            runs.append((system, manifest | {"settings": settings | {"system": system}}, rows))
        self.assertEqual([r["answer"] for r in silver_rows(runs)], ["A", "B", "C"])
        with self.assertRaisesRegex(ValueError, "all three"):
            silver_rows(runs[:2])
        runs[0][1]["split"] = "final-pooled-reduced"
        with self.assertRaisesRegex(ValueError, "never"):
            silver_rows(runs)

    def test_binary_merge_removes_final_and_silver_overlap(self):
        silver = [dict(id="a", question="First", answer="A", dataset_name="nq")]
        binary = [dict(id="b", question="First", answer="B", dataset_name="nq"),
                  dict(id="c", question="Held out", answer="B", dataset_name="nq"),
                  dict(id="d", question="Train", answer="B", dataset_name="nq")]
        result = merge_binary(silver, binary, [Question("z", "Held out", ("X",))])
        self.assertEqual([r["id"] for r in result], ["d", "a"])


if __name__ == "__main__":
    unittest.main()
