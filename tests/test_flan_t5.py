import unittest

from trustrag.flan_t5 import choice_prefixes, optional_text, parse_claims, parse_route
from trustrag.models import ModelError
from trustrag.evaluation import build_report


class FlanOutputTests(unittest.TestCase):
    def test_route_constraints_handle_shared_token_prefixes(self):
        allowed = choice_prefixes([[4, 8, 1], [4, 9, 1], [5, 1]])
        self.assertEqual(allowed[()], [4, 5])
        self.assertEqual(allowed[(4,)], [8, 9])
        self.assertEqual(allowed[(4, 8)], [1])
    def test_only_explicit_abstentions_are_null(self):
        self.assertIsNone(optional_text("unanswerable."))
        self.assertIsNone(optional_text("None"))
        self.assertEqual(optional_text("Unknown Soldier"), "Unknown Soldier")
        with self.assertRaises(ModelError):
            optional_text("   ")

    def test_invalid_router_output_is_an_error(self):
        self.assertEqual(parse_route("Multi."), "multi")
        with self.assertRaises(ModelError):
            parse_route("The answer is Paris")

    def test_numbered_claims_and_abstentions(self):
        self.assertEqual(parse_claims("1. Paris is in France.\n2. Paris is its capital."),
                         ["Paris is in France.", "Paris is its capital."])
        with self.assertRaises(ModelError):
            parse_claims("unanswerable")

    def test_report_does_not_pair_different_inference_precisions(self):
        common = {"dataset": "hotpotqa", "split": "pilot", "questions": [], "questions_sha256": "same",
                  "backend": "flan-t5", "code_sha256": "same", "index": None,
                  "model": "google/flan-t5-xl", "model_version": "same"}
        settings = {"top_k": 3, "max_hops": 2, "max_context_chars": 5000, "k": 0, "threshold": 0.0}
        baseline = {**common, "dtype": "float32", "settings": {**settings, "system": "single-step"}}
        current = {**common, "dtype": "bfloat16", "settings": {**settings, "system": "adaptive"}}
        report = build_report([("baseline", baseline, []), ("current", current, [])], {})
        self.assertNotIn("single_step_run_id", report["summary"][1])
