import unittest

from trustrag.flan_t5 import FlanT5Model
from trustrag.models import (ChatModel, ModelError, answer_matches_options, ascii_fold, comparison_options,
                             introduced_terms, matching_option, question_type, restore_spelling)

FILMS = "Which film came out earlier, Vivaha Bandham or The Night Visitor?"
FILM_EVIDENCE = ["Vivaha Bandham\nVivaha Bandham is a 1964 Telugu drama film.",
                 "Night Visitor\nNight Visitor is a 1989 American horror film."]
BORN = "Who was born first, Giorgio Vallebuona or Glenn W. Burton?"
BORN_EVIDENCE = ["Glenn W. Burton\nGlenn W. Burton (May 5, 1910 - November 22, 2005) was an American botanist.",
                 "Giorgio Vallebuona\nGiorgio Vallebuona (born 1987) is a Peruvian footballer."]
SONG = "Glad to Be Unhappy is a song composed by what American?"
CHURCHES = ("Are both churches, Basilica Of St. Lucia, Timotes and Saint Augustine By The Sea Catholic Church, "
            "located in the same country?")
CHURCH_EVIDENCE = ["Basilica of St. Lucia, Timotes\nThe Basilica of St. Lucia is a church in Timotes, Venezuela.",
                   "Saint Augustine By The Sea Catholic Church\nSaint Augustine By The Sea is a church in "
                   "Honolulu, Hawaii, United States."]
COMPARATIVE_WORDS = (" than ", "earlier", "later", " same ", "both", "first")
DANE = "Who was born first, Robert Heetmøller or Lars Røkkum?"
DANE_EVIDENCE = ["Robert Heetmøller\nRobert Heetmøller (born 1962) is a Danish rower.",
                 "Lars Røkkum\nLars Røkkum (born 1975) is a Danish footballer."]


def scripted_flan(outputs):
    """A FlanT5Model with no weights; generate() replays scripted text keyed by output label."""
    model = object.__new__(FlanT5Model)
    model.calls = []

    def generate(instruction, fields, label, output_limit, choices=None):
        model.calls.append({"label": label, "instruction": instruction, "fields": dict(fields)})
        return outputs[label]
    model.generate = generate
    return model


def scripted_chat(claim, claims):
    model = ChatModel("http://unused", "fake", 1, 64)
    model.calls = []

    def ask(instruction, inputs):
        model.calls.append(inputs)
        return {"claim": claim} if '{"claim"' in instruction else {"claims": claims}
    model.ask = ask
    return model


class QuestionTypeTests(unittest.TestCase):
    def test_comparison_with_explicit_options(self):
        self.assertEqual(question_type(FILMS, "Vivaha Bandham"), "comparison")
        self.assertEqual(question_type(BORN), "comparison")
        self.assertEqual(question_type("Was Bank of America or Wells Fargo founded first?"), "comparison")

    def test_comparison_with_comparative_word_and_two_entities(self):
        self.assertEqual(question_type(CHURCHES, "no"), "comparison")
        self.assertEqual(question_type("Did Ada Lovelace live longer than Charles Babbage?"), "comparison")

    def test_yes_no(self):
        self.assertEqual(question_type("Is Paris the capital of France?"), "yes_no")
        self.assertEqual(question_type("Has the river ever flooded?"), "yes_no")
        self.assertEqual(question_type("Paris is the capital of which country?", "Yes"), "yes_no")

    def test_factoid(self):
        self.assertEqual(question_type(SONG, "Richard Rodgers"), "factoid")
        self.assertEqual(question_type("Who wrote more than ten novels?"), "factoid")  # one entity only
        self.assertEqual(question_type("Which instruments did John Lennon play?"), "factoid")

    def test_option_detection_and_matching(self):
        self.assertEqual(comparison_options(FILMS), ("Vivaha Bandham", "The Night Visitor"))
        self.assertEqual(comparison_options(BORN), ("Giorgio Vallebuona", "Glenn W. Burton"))
        self.assertIsNone(comparison_options(CHURCHES))
        options = comparison_options(FILMS)
        self.assertTrue(answer_matches_options("vivaha bandham", options))
        self.assertTrue(answer_matches_options("Night Visitor", options))
        self.assertFalse(answer_matches_options("Vivaha", ("Vivahas Bandham", "X")))
        self.assertFalse(answer_matches_options("1964", options))


class ClaimConversionTests(unittest.TestCase):
    def test_factoid_returns_one_holistic_claim(self):
        model = scripted_flan({"Sentence": "Glad to Be Unhappy is a song composed by Richard Rodgers.\n"
                                           "Richard Rodgers was American."})
        self.assertEqual(model.claims(SONG, "Richard Rodgers", ["Richard Rodgers was an American composer."]),
                         ["Glad to Be Unhappy is a song composed by Richard Rodgers."])
        self.assertEqual([call["label"] for call in model.calls], ["Sentence"])
        self.assertNotIn("Evidence", model.calls[0]["fields"])  # factoid conversion sees no evidence

    def test_comparison_returns_attribute_claim_per_entity(self):
        model = scripted_flan({"Statements": "Vivaha Bandham was released in 1964.\n"
                                             "Night Visitor was released in 1989.\n"
                                             "Vivaha Bandham was released earlier than The Night Visitor."})
        claims = model.claims(FILMS, "Vivaha Bandham", FILM_EVIDENCE)
        self.assertEqual(claims, ["Vivaha Bandham was released in 1964.", "Night Visitor was released in 1989."])
        for claim in claims:
            self.assertFalse(any(word in f" {claim.casefold()} " for word in COMPARATIVE_WORDS), claim)
        call = model.calls[0]
        self.assertEqual(call["label"], "Statements")
        self.assertEqual(call["fields"]["Entities"], "Vivaha Bandham; The Night Visitor")
        self.assertIn("1964 Telugu drama film", call["fields"]["Evidence"])
        self.assertIn("Copy names, dates and numbers exactly", call["instruction"])

    def test_missing_entity_attribute_keeps_existing_claims(self):
        model = scripted_flan({"Statements": "Glenn W. Burton was born on May 5, 1910.\nnone"})
        self.assertEqual(model.claims(BORN, "Glenn W. Burton", BORN_EVIDENCE[:1]),
                         ["Glenn W. Burton was born on May 5, 1910."])

    def test_yes_no_handled_like_comparison(self):
        model = scripted_flan({"Statements": "Yes, both are in the same country.\n"
                                             "The Basilica of St. Lucia is located in Venezuela.\n"
                                             "Saint Augustine By The Sea Catholic Church is located in the "
                                             "United States."})
        self.assertEqual(model.claims(CHURCHES, "no", CHURCH_EVIDENCE), [
            "The Basilica of St. Lucia is located in Venezuela.",
            "Saint Augustine By The Sea Catholic Church is located in the United States.",
        ])
        plain = scripted_flan({"Statements": "Paris is the capital of France."})
        self.assertEqual(plain.claims("Is Paris the capital of France?", "yes", ["Paris is the capital of France."]),
                         ["Paris is the capital of France."])
        self.assertEqual(plain.calls[0]["label"], "Statements")

    def test_hallucination_filter_drops_unseen_names_and_years(self):
        question = "Who directed There's That Woman Again, Alexander Hall or Mervyn LeRoy?"
        evidence = ["There's That Woman Again is a 1938 comedy film directed by Alexander Hall."]
        self.assertEqual(introduced_terms("There's That Woman Again was directed by John Hughes.",
                                          question + " Alexander Hall " + evidence[0]), ["John Hughes"])
        self.assertEqual(introduced_terms("Alexander Hall directed it in 1941.", question + evidence[0]), ["1941"])
        model = scripted_flan({"Statements": "There's That Woman Again was directed by John Hughes.\n"
                                             "There's That Woman Again was directed by Alexander Hall."})
        self.assertEqual(model.claims(question, "Alexander Hall", evidence),
                         ["There's That Woman Again was directed by Alexander Hall."])

    def test_all_attribute_claims_dropped_falls_back_to_factoid_sentence(self):
        model = scripted_flan({"Statements": "Vivaha Bandham was directed by John Hughes.\nnone",
                               "Sentence": "Vivaha Bandham came out earlier than The Night Visitor."})
        self.assertEqual(model.claims(FILMS, "Vivaha Bandham", FILM_EVIDENCE),
                         ["Vivaha Bandham came out earlier than The Night Visitor."])
        self.assertEqual([call["label"] for call in model.calls], ["Statements", "Sentence"])

    def test_old_meta_template_never_appears(self):
        model = scripted_flan({"Statements": "Vivaha Bandham was released in 1964.",
                               "Sentence": "Vivaha Bandham came out earlier."})
        for evidence in (FILM_EVIDENCE, []):
            claims = model.claims(FILMS, "Vivaha Bandham", evidence)
            self.assertFalse(any("is the answer to" in claim or ", not " in claim for claim in claims), claims)

    def test_answer_not_in_options_no_longer_raises(self):
        model = scripted_flan({"Statements": "Vivaha Bandham was released in 1964."})
        self.assertEqual(model.claims(FILMS, "1964", FILM_EVIDENCE), ["Vivaha Bandham was released in 1964."])
        self.assertEqual([call["label"] for call in model.calls], ["Statements"])

    def test_empty_or_abstaining_factoid_output_is_an_error(self):
        with self.assertRaises(ModelError):
            scripted_flan({"Sentence": "unanswerable"}).claims(SONG, "Richard Rodgers")
        with self.assertRaises(ModelError):
            scripted_chat("", []).claims(SONG, "Richard Rodgers")

    def test_chat_model_mirrors_flan_logic(self):
        model = scripted_chat("Vivaha Bandham came out earlier.",
                              ["Vivaha Bandham was released in 1964.", "Vivaha Bandham was released in 1964.",
                               "Night Visitor was released in 1989."])
        self.assertEqual(model.claims(FILMS, "Vivaha Bandham", FILM_EVIDENCE),
                         ["Vivaha Bandham was released in 1964.", "Night Visitor was released in 1989."])
        self.assertEqual(model.calls[0]["entities"], ["Vivaha Bandham", "The Night Visitor"])
        self.assertEqual(scripted_chat("Glad to Be Unhappy was composed by Richard Rodgers.", []).claims(
            SONG, "Richard Rodgers", FILM_EVIDENCE), ["Glad to Be Unhappy was composed by Richard Rodgers."])
        self.assertEqual(scripted_chat("Fallback sentence.", []).claims(FILMS, "Vivaha Bandham", FILM_EVIDENCE),
                         ["Fallback sentence."])


class UnicodeOptionTests(unittest.TestCase):
    def test_ascii_fold_matches_tokenizer_dropped_letters(self):
        self.assertEqual(ascii_fold("Heetmøller"), ascii_fold("Heetmller"))
        self.assertEqual(ascii_fold("Heetmøller"), "heetmller")
        self.assertEqual(ascii_fold("Røkkum"), ascii_fold("Rkkum"))
        self.assertEqual(ascii_fold("Café"), "cafe")  # combining marks are removed, the base letter kept

    def test_option_matching_after_folding(self):
        options = comparison_options(DANE)
        self.assertEqual(options, ("Robert Heetmøller", "Lars Røkkum"))
        self.assertTrue(answer_matches_options("Robert Heetmller", options))
        self.assertTrue(answer_matches_options("Rkkum", options))
        self.assertEqual(matching_option("Robert Heetmller", options), "Robert Heetmøller")
        self.assertEqual(matching_option("Lars Rkkum", options), "Lars Røkkum")
        self.assertEqual(matching_option("Rkkum", options), "Lars Røkkum")
        self.assertIsNone(matching_option("Heetm", options))  # still whole-word matching
        self.assertFalse(answer_matches_options("Heetm", options))

    def test_restore_spelling_is_word_level(self):
        options = ("Robert Heetmøller", "Lars Røkkum")
        self.assertEqual(restore_spelling("Robert Heetmller was born in 1962.", options),
                         "Robert Heetmøller was born in 1962.")
        self.assertEqual(restore_spelling("Rkkum was born in 1975.", options), "Røkkum was born in 1975.")
        self.assertEqual(restore_spelling("Vivaha Bandham was released in 1964.", options),
                         "Vivaha Bandham was released in 1964.")

    def test_original_spelling_used_in_claims(self):
        model = scripted_flan({"Statements": "Robert Heetmller was born in 1962.\nLars Rkkum was born in 1975."})
        self.assertEqual(model.claims(DANE, "Robert Heetmller", DANE_EVIDENCE),
                         ["Robert Heetmøller was born in 1962.", "Lars Røkkum was born in 1975."])
        chat = scripted_chat("unused", ["Robert Heetmller was born in 1962."])
        self.assertEqual(chat.claims(DANE, "Robert Heetmller", DANE_EVIDENCE), ["Robert Heetmøller was born in 1962."])


if __name__ == "__main__":
    unittest.main()
