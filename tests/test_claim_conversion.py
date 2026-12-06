import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from trustrag.flan_t5 import FlanT5Model, parse_claims
from trustrag.models import ChatModel, ModelError, validate_claims
from trustrag.pipeline import Trace, verify


def main(claim):
    return {"claim": claim, "role": "main"}


def condition(claim):
    return {"claim": claim, "role": "condition"}


def scored_verify(claims, scores):
    model, verifier, trace = Mock(), Mock(), Trace()
    model.claims.return_value = claims
    verifier.scores.return_value = scores
    unsupported = verify("Q?", "A", [{"id": "p", "text": "evidence"}], SimpleNamespace(threshold=0.5),
                         model, verifier, trace)
    return unsupported, trace


class ClaimConversionTests(unittest.TestCase):
    def test_both_backends_reject_invalid_claims(self):
        invalid = [None, [], "Paris.", [None], [" "], ["none"],
                   ["Paris is in France.", "unknown."], ["Where is Paris?"]]
        chat = ChatModel("http://unused", "test", 1, 160)
        for claims in invalid:
            with self.subTest(claims=claims):
                chat.ask = Mock(return_value={"main_claims": claims})
                with self.assertRaises(ModelError):
                    chat.claims("Where is Paris?", "France")
                if isinstance(claims, list) and all(isinstance(c, str) for c in claims):
                    with self.assertRaises(ModelError):
                        parse_claims("\n".join(claims))

    def test_cleaning_preserves_negation_numbers_and_names(self):
        self.assertEqual(
            parse_claims("1. Dana did not win in 2010.\n- Unknown Soldier is a memorial.\n"
                         "2) Dana did not win in 2010."),
            [main("Dana did not win in 2010."), main("Unknown Soldier is a memorial.")],
        )
        self.assertEqual(validate_claims(["  Seattle has two celebrations yearly.  "]),
                         [main("Seattle has two celebrations yearly.")])

    def test_empty_conversion_cannot_verify_a_nonempty_answer(self):
        model, verifier, trace = Mock(), Mock(), Trace()
        model.claims.return_value = []
        with self.assertRaises(ModelError):
            verify("Where is Paris?", "France", [{"id": "p", "text": "Paris is in France."}],
                   SimpleNamespace(threshold=0.5), model, verifier, trace)
        verifier.scores.assert_not_called()
        self.assertEqual(trace.verifications, [])

    def test_abstained_answer_does_not_require_claims(self):
        model, verifier, trace = Mock(), Mock(), Trace()
        self.assertEqual(verify("Where?", None, [], SimpleNamespace(threshold=0.5),
                                model, verifier, trace), [])
        model.claims.assert_not_called()
        self.assertEqual(trace.verifications[0]["status"], "no_answer")

    def test_claim_generation_rejects_a_truncated_output(self):
        model = FlanT5Model.__new__(FlanT5Model)
        model.max_tokens, model.max_input_tokens, model.device = 160, 2048, "cpu"
        model.torch = MagicMock()
        token_ids = Mock(shape=(1, 4))
        model.tokenizer = Mock(return_value={"input_ids": token_ids})
        model.tokenizer.eos_token_id = 1
        model.tokenizer.decode.return_value = "Dana won in 2010."
        model.model = Mock()
        for final_token, complete in [(9, False), (1, True)]:
            with self.subTest(final_token=final_token):
                model.model.generate.return_value = [[Mock(item=Mock(return_value=final_token))]]
                if complete:
                    self.assertEqual(model.claims("Who won in 2010?", "Dana"), [main("Dana won in 2010.")])
                else:
                    with self.assertRaisesRegex(ModelError, "output limit"):
                        model.claims("Who won in 2010?", "Dana")

    def test_tagged_flan_output_keeps_roles_on_one_line(self):
        # T5 cannot emit newlines, so tags are the only delimiter.
        self.assertEqual(
            parse_claims("main: John won the race. condition: John was born in 1992. "
                         "Main: John won the cup."),
            [main("John won the race."), condition("John was born in 1992."), main("John won the cup.")],
        )
        with self.assertRaisesRegex(ModelError, "untagged"):
            parse_claims("Sure. main: John won the race.")
        with self.assertRaises(ModelError):
            parse_claims("main: unknown")

    def test_roles_validate_and_never_leave_answer_ungated(self):
        self.assertEqual(validate_claims([condition("A is B."), condition("C is D.")]),
                         [main("A is B."), main("C is D.")])
        self.assertEqual(validate_claims([condition("A is B."), main("A is B.")]), [main("A is B.")])
        with self.assertRaises(ModelError):
            validate_claims([{"claim": "A is B.", "role": "other"}])

    def test_chat_backend_returns_roles(self):
        chat = ChatModel("http://unused", "test", 1, 160)
        chat.ask = Mock(return_value={"main_claims": ["Ann won."], "condition_claims": ["Ann was born in 1990."]})
        self.assertEqual(chat.claims("Who, born in 1990, won?", "Ann"),
                         [main("Ann won."), condition("Ann was born in 1990.")])
        chat.ask = Mock(return_value={"condition_claims": ["Ann was born in 1990."]})
        with self.assertRaises(ModelError):
            chat.claims("Who, born in 1990, won?", "Ann")

    def test_only_main_claims_gate_acceptance(self):
        unsupported, trace = scored_verify([main("Ann won."), condition("Ann was born in 1990.")], [0.9, 0.1])
        self.assertEqual(unsupported, [])
        self.assertEqual([(c["role"], c["supported"]) for c in trace.verifications[0]["claims"]],
                         [("main", True), ("condition", False)])
        unsupported, _ = scored_verify([main("Ann won."), condition("Ann was born in 1990.")], [0.1, 0.9])
        self.assertEqual(unsupported, ["Ann won."])

    def test_untyped_claims_are_all_gated(self):
        unsupported, _ = scored_verify(["Ann won.", "Ann ran."], [0.9, 0.1])
        self.assertEqual(unsupported, ["Ann ran."])
