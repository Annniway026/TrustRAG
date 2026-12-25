import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from trustrag.flan_t5 import ATTRIBUTE_INSTRUCTION, CLAIM_INSTRUCTION, FlanT5Model
from trustrag.models import (CLAIM_CONVERSION_VERSION, ChatModel, ModelError, ascii_fold, comparison_options,
                             introduced_terms, matching_option, question_type, restore_spelling)
from trustrag.pipeline import Trace, verify

FILMS = "Which film came out earlier, Vivaha Bandham or The Night Visitor?"
FILM_EVIDENCE = ["Wikipedia Title: Vivaha Bandham\nVivaha Bandham is a 1964 Telugu drama film.",
                 "Wikipedia Title: Night Visitor\nNight Visitor is a 1989 American horror film."]
BORN = "Who was born first, Giorgio Vallebuona or Glenn W. Burton?"
BORN_EVIDENCE = ["Glenn W. Burton (May 5, 1910 - November 22, 2005) was an American botanist."]
CHURCHES = ("Are both churches, Basilica Of St. Lucia, Timotes and Saint Augustine By The Sea Catholic Church, "
            "located in the same country?")
CHURCH_EVIDENCE = ["The Basilica of St. Lucia is a church in Timotes, Venezuela.",
                   "Saint Augustine By The Sea is a church in Honolulu, Hawaii, United States."]
CAPITAL = "Is Canberra the capital of Australia?"
CAPITAL_EVIDENCE = ["Canberra is the capital city of Australia."]
DANE = "Who was born first, Robert Heetmøller or Lars Røkkum?"
DANE_EVIDENCE = ["Robert Heetmøller (born 1962) is a Danish rower.",
                 "Lars Røkkum (born 1975) is a Danish footballer."]
SONG = "Glad to Be Unhappy is a song composed by what American?"


def main(claim):
    return {"claim": claim, "role": "main"}


def condition(claim):
    return {"claim": claim, "role": "condition"}


def scripted_flan(attributes=None, tagged=None):
    """A FlanT5Model with no weights; generate() replays text for the attribute or tagged prompt."""
    model = object.__new__(FlanT5Model)
    model.calls = []

    def generate(instruction, fields, label, output_limit, require_complete=False):
        kind = {ATTRIBUTE_INSTRUCTION: "attributes", CLAIM_INSTRUCTION: "tagged"}[instruction]
        model.calls.append({"kind": kind, "fields": dict(fields)})
        output = {"attributes": attributes, "tagged": tagged}[kind]
        if isinstance(output, Exception):
            raise output
        return output
    model.generate = generate
    return model


def scripted_chat(attributes, main_claims=("Fallback claim.",)):
    model = ChatModel("http://unused", "test", 1, 160)
    model.calls = []

    def ask(instruction, inputs):
        kind = "attributes" if "attribute_claims" in instruction else "tagged"
        model.calls.append({"kind": kind, "inputs": inputs})
        return {"attribute_claims": attributes} if kind == "attributes" else {"main_claims": list(main_claims)}
    model.ask = ask
    return model


def kinds(model):
    return [call["kind"] for call in model.calls]


class QuestionTypeTests(unittest.TestCase):
    def test_comparison(self):
        self.assertEqual(question_type(FILMS, "Vivaha Bandham"), "comparison")
        self.assertEqual(question_type(BORN), "comparison")
        self.assertEqual(question_type("Was Bank of America or Wells Fargo founded first?"), "comparison")
        self.assertEqual(question_type(CHURCHES, "no"), "comparison")
        self.assertEqual(question_type("Did Ada Lovelace live longer than Charles Babbage?"), "comparison")
        self.assertEqual(comparison_options(FILMS), ("Vivaha Bandham", "The Night Visitor"))
        self.assertEqual(comparison_options(BORN), ("Giorgio Vallebuona", "Glenn W. Burton"))

    def test_yes_no(self):
        self.assertEqual(question_type(CAPITAL), "yes_no")
        self.assertEqual(question_type("Has the river ever flooded?"), "yes_no")
        self.assertEqual(question_type("Paris is the capital of which country?", "Yes"), "yes_no")

    def test_factoid(self):
        self.assertEqual(question_type(SONG, "Richard Rodgers"), "factoid")
        self.assertEqual(question_type("Who wrote more than ten novels?"), "factoid")  # one entity only
        self.assertEqual(question_type("Which instruments did John Lennon play?"), "factoid")
        self.assertEqual(question_type(""), "factoid")


class EntityAttributeClaimTests(unittest.TestCase):
    def test_comparison_gives_per_entity_main_claims_and_no_gated_comparison(self):
        model = scripted_flan("main: Vivaha Bandham was released in 1964. main: Night Visitor was released in "
                              "1989. main: Vivaha Bandham was released earlier than The Night Visitor.")
        claims = model.claims(FILMS, "Vivaha Bandham", FILM_EVIDENCE)
        self.assertEqual(claims, [main("Vivaha Bandham was released in 1964."),
                                  main("Night Visitor was released in 1989.")])
        self.assertFalse(any(" than " in c["claim"] for c in claims))
        self.assertEqual(kinds(model), ["attributes"])
        self.assertEqual(model.calls[0]["fields"]["Entities"], "Vivaha Bandham; The Night Visitor")
        self.assertIn("1964 Telugu drama film", model.calls[0]["fields"]["Evidence"])

    def test_entity_without_attribute_in_evidence_gets_no_claim(self):
        model = scripted_flan("main: Glenn W. Burton was born on May 5, 1910. main: none")
        self.assertEqual(model.claims(BORN, "Glenn W. Burton", BORN_EVIDENCE),
                         [main("Glenn W. Burton was born on May 5, 1910.")])

    def test_yes_no_handled_the_same_way(self):
        model = scripted_flan("main: Yes, both are in the same country. "
                              "main: The Basilica of St. Lucia is located in Venezuela. "
                              "main: Saint Augustine By The Sea Catholic Church is located in the United States.")
        self.assertEqual(model.claims(CHURCHES, "no", CHURCH_EVIDENCE), [
            main("The Basilica of St. Lucia is located in Venezuela."),
            main("Saint Augustine By The Sea Catholic Church is located in the United States."),
        ])
        model = scripted_flan("main: Yes. main: Canberra is the capital city of Australia.")
        self.assertEqual(model.claims(CAPITAL, "yes", CAPITAL_EVIDENCE),
                         [main("Canberra is the capital city of Australia.")])
        self.assertEqual(kinds(model), ["attributes"])
        chat = scripted_chat(["Canberra is the capital city of Australia."])
        self.assertEqual(chat.claims(CAPITAL, "yes", CAPITAL_EVIDENCE),
                         [main("Canberra is the capital city of Australia.")])
        self.assertEqual(chat.calls[0]["inputs"]["entities"], ["Canberra", "Australia"])

    def test_fallback_to_unchanged_tagged_conversion(self):
        tagged = "main: Vivaha Bandham came out earlier than The Night Visitor. condition: It is a film."
        expected = [main("Vivaha Bandham came out earlier than The Night Visitor."), condition("It is a film.")]
        for attributes in ["main: The film was released earlier than the other film. main: none",
                           "unknown", ModelError("FLAN-T5 claim conversion reached its output limit")]:
            with self.subTest(attributes=attributes):
                model = scripted_flan(attributes, tagged)
                self.assertEqual(model.claims(FILMS, "Vivaha Bandham", FILM_EVIDENCE), expected)
                self.assertEqual(kinds(model), ["attributes", "tagged"])
        chat = scripted_chat([], ["Vivaha Bandham came out earlier than The Night Visitor."])
        self.assertEqual(chat.claims(FILMS, "Vivaha Bandham", FILM_EVIDENCE),
                         [main("Vivaha Bandham came out earlier than The Night Visitor.")])
        self.assertEqual(kinds(chat), ["attributes", "tagged"])

    def test_hallucination_filter_drops_invented_name_and_year(self):
        question = "Who directed There's That Woman Again, Alexander Hall or Mervyn LeRoy?"
        evidence = ["There's That Woman Again is a 1938 comedy film directed by Alexander Hall."]
        source = "\n".join([question, "Alexander Hall", *evidence])
        self.assertEqual(introduced_terms("There's That Woman Again was directed by John Hughes.", source),
                         ["John Hughes"])
        self.assertEqual(introduced_terms("Alexander Hall directed it in 1941.", source), ["1941"])
        self.assertEqual(introduced_terms("Alexander Hall directed it in 1938.", source), [])
        model = scripted_flan("main: There's That Woman Again was directed by John Hughes. "
                              "main: There's That Woman Again was directed by Alexander Hall.")
        self.assertEqual(model.claims(question, "Alexander Hall", evidence),
                         [main("There's That Woman Again was directed by Alexander Hall.")])

    def test_claims_without_evidence_use_tagged_conversion(self):
        for question, answer in [(SONG, "Richard Rodgers"), (FILMS, "Vivaha Bandham"), (CAPITAL, "yes")]:
            with self.subTest(question=question):
                model = scripted_flan(tagged="main: Richard Rodgers composed it.")
                self.assertEqual(model.claims(question, answer), [main("Richard Rodgers composed it.")])
                self.assertEqual(model.claims(question, answer, []), [main("Richard Rodgers composed it.")])
                self.assertEqual(kinds(model), ["tagged", "tagged"])
                self.assertEqual(scripted_chat([]).claims(question, answer), [main("Fallback claim.")])

    def test_factoid_ignores_evidence(self):
        model = scripted_flan(tagged="main: Glad to Be Unhappy was composed by Richard Rodgers. "
                                     "condition: Richard Rodgers was American.")
        self.assertEqual(model.claims(SONG, "Richard Rodgers", ["Richard Rodgers was an American composer."]),
                         [main("Glad to Be Unhappy was composed by Richard Rodgers."),
                          condition("Richard Rodgers was American.")])
        self.assertEqual(kinds(model), ["tagged"])
        self.assertNotIn("Evidence", model.calls[0]["fields"])

    def test_pipeline_passes_evidence_texts(self):
        model, verifier, trace = Mock(), Mock(), Trace()
        model.claims.return_value = [main("Vivaha Bandham was released in 1964.")]
        verifier.scores.return_value = [0.9]
        contexts = [{"id": str(i), "text": text} for i, text in enumerate(FILM_EVIDENCE)]
        self.assertEqual(verify(FILMS, "Vivaha Bandham", contexts, SimpleNamespace(threshold=0.5),
                                model, verifier, trace), [])
        model.claims.assert_called_once_with(FILMS, "Vivaha Bandham", FILM_EVIDENCE)

    def test_version_marks_new_runs(self):
        self.assertTrue(CLAIM_CONVERSION_VERSION.endswith("+entity-attributes"))


class UnicodeOptionTests(unittest.TestCase):
    def test_ascii_fold_matches_tokenizer_dropped_letters(self):
        self.assertEqual(ascii_fold("Heetmøller"), ascii_fold("Heetmller"))
        self.assertEqual(ascii_fold("Heetmøller"), "heetmller")
        self.assertEqual(ascii_fold("Røkkum"), ascii_fold("Rkkum"))
        self.assertEqual(ascii_fold("Café"), "cafe")  # combining marks are removed, the base letter kept

    def test_option_matching_is_whole_word_and_never_raises(self):
        options = comparison_options(DANE)
        self.assertEqual(options, ("Robert Heetmøller", "Lars Røkkum"))
        self.assertEqual(matching_option("Robert Heetmller", options), "Robert Heetmøller")
        self.assertEqual(matching_option("Heetmller", options), "Robert Heetmøller")
        self.assertEqual(matching_option("Lars Rkkum", options), "Lars Røkkum")
        self.assertEqual(matching_option("Rkkum", options), "Lars Røkkum")
        self.assertIsNone(matching_option("Heetm", options))
        self.assertIsNone(matching_option("1962", options))
        self.assertIsNone(matching_option("", options))

    def test_restore_spelling_is_word_level(self):
        options = ("Robert Heetmøller", "Lars Røkkum")
        self.assertEqual(restore_spelling("Robert Heetmller was born in 1962.", options),
                         "Robert Heetmøller was born in 1962.")
        self.assertEqual(restore_spelling("Rkkum was born in 1975.", options), "Røkkum was born in 1975.")
        self.assertEqual(restore_spelling("Vivaha Bandham was released in 1964.", options),
                         "Vivaha Bandham was released in 1964.")

    def test_original_spelling_in_claims_and_answer_unchanged(self):
        model = scripted_flan("main: Robert Heetmller was born in 1962. main: Lars Rkkum was born in 1975.")
        self.assertEqual(model.claims(DANE, "Robert Heetmller", DANE_EVIDENCE),
                         [main("Robert Heetmøller was born in 1962."), main("Lars Røkkum was born in 1975.")])
        chat = scripted_chat(["Robert Heetmller was born in 1962."])
        self.assertEqual(chat.claims(DANE, "Robert Heetmller", DANE_EVIDENCE),
                         [main("Robert Heetmøller was born in 1962.")])
        fallback = scripted_flan("none", "main: Robert Heetmller was born before Lars Rkkum.")
        self.assertEqual(fallback.claims(DANE, "Robert Heetmller", DANE_EVIDENCE),
                         [main("Robert Heetmøller was born before Lars Røkkum.")])
        self.assertEqual(fallback.calls[1]["fields"]["Proposed answer"], "Robert Heetmller")

    def test_answer_matching_neither_option_does_not_raise(self):
        model = scripted_flan("main: Robert Heetmøller was born in 1962.")
        self.assertEqual(model.claims(DANE, "1962", DANE_EVIDENCE), [main("Robert Heetmøller was born in 1962.")])


if __name__ == "__main__":
    unittest.main()
