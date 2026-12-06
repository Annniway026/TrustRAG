import unittest

from trustrag.flan_t5 import FlanT5Model
from trustrag.models import ChatModel, ModelError, comparison_options, finalize_claims

COMPARISON = "Who opened for more international artists, Blue Peter or X?"
LIST = "Which instruments did John Lennon play?"


def scripted_flan(outputs):
    """A FlanT5Model with no weights; generate() replays scripted text keyed by output label."""
    model = object.__new__(FlanT5Model)
    model.calls = []

    def generate(instruction, fields, label, output_limit, choices=None):
        model.calls.append((label, output_limit, instruction))
        return outputs[label]
    model.generate = generate
    return model


def scripted_chat(holistic, claims):
    model = ChatModel("http://unused", "fake", 1, 64)
    model.ask = lambda instruction, inputs: {"claim": holistic} if '{"claim"' in instruction else {"claims": claims}
    return model


class ClaimConversionTests(unittest.TestCase):
    def test_comparison_keeps_both_entities(self):
        model = scripted_flan({
            "Sentence": "Blue Peter opened for more international artists than X.",
            "Statements": "Blue Peter opened for more international artists.",
        })
        claims = model.claims(COMPARISON, "Blue Peter")
        text = " ".join(claims).casefold()
        self.assertIn("blue peter", text)
        self.assertIn(" x", text)
        self.assertEqual(claims[0], "Blue Peter opened for more international artists than X.")

    def test_comparison_template_added_when_model_drops_option(self):
        model = scripted_flan({
            "Sentence": "Blue Peter opened for more international artists.",
            "Statements": "Blue Peter opened for more international artists.",
        })
        self.assertEqual(model.claims(COMPARISON, "Blue Peter"), [
            "Blue Peter opened for more international artists.",
            f"Blue Peter, not X, is the answer to: {COMPARISON}",
        ])

    def test_option_match_uses_word_boundaries(self):
        claims = finalize_claims("Blue Peter impressed experts.", [], COMPARISON, "Blue Peter")
        self.assertEqual(claims[-1], f"Blue Peter, not X, is the answer to: {COMPARISON}")

    def test_list_question_yields_one_claim_per_item(self):
        model = scripted_flan({
            "Sentence": "John Lennon played the guitar, the piano and the harmonica.",
            "Statements": "1. John Lennon played the guitar.\n2. John Lennon played the piano.\n"
                          "3. John Lennon played the harmonica.",
        })
        claims = model.claims(LIST, "guitar, piano and harmonica")
        self.assertEqual(claims[1:], ["John Lennon played the guitar.", "John Lennon played the piano.",
                                      "John Lennon played the harmonica."])

    def test_holistic_claim_is_first_and_deduplicated(self):
        model = scripted_flan({
            "Sentence": "Paris is the capital of France.",
            "Statements": "Paris is the capital of France.\nParis is in France.",
        })
        self.assertEqual(model.claims("What is the capital of France?", "Paris"),
                         ["Paris is the capital of France.", "Paris is in France."])
        self.assertEqual([call[0] for call in model.calls], ["Sentence", "Statements"])
        self.assertIn("Muse or Coldplay", model.calls[1][2])  # few-shot comparison example
        self.assertIn("John Lennon", model.calls[1][2])       # few-shot list example

    def test_abstaining_claim_output_is_an_error(self):
        model = scripted_flan({"Sentence": "unanswerable", "Statements": "Paris is in France."})
        with self.assertRaises(ModelError):
            model.claims("What is the capital of France?", "Paris")

    def test_chat_model_mirrors_flan_logic(self):
        model = scripted_chat("Blue Peter opened for more international artists than X.",
                              ["Blue Peter opened for more international artists.",
                               "Blue Peter opened for more international artists."])
        self.assertEqual(model.claims(COMPARISON, "Blue Peter"), [
            "Blue Peter opened for more international artists than X.",
            "Blue Peter opened for more international artists.",
        ])
        with self.assertRaises(ModelError):
            scripted_chat("", ["x"]).claims(COMPARISON, "Blue Peter")

    def test_comparison_option_detection(self):
        self.assertEqual(comparison_options(COMPARISON), ("Blue Peter", "X"))
        self.assertEqual(comparison_options("Which is older: the Eiffel Tower or Big Ben?"),
                         ("the Eiffel Tower", "Big Ben"))
        self.assertEqual(comparison_options("Was Bank of America or Wells Fargo founded first?"),
                         ("Bank of America", "Wells Fargo"))
        self.assertIsNone(comparison_options("Do cats or dogs sleep more?"))
        self.assertIsNone(comparison_options(LIST))
        # The answer matches neither option: both are named in the template.
        self.assertEqual(finalize_claims("Yes.", [], "Is it A or B?", "Yes")[-1],
                         "Yes, not A or B, is the answer to: Is it A or B?")


if __name__ == "__main__":
    unittest.main()
