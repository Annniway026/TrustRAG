import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from trustrag import wiki
from trustrag.compare import FixedRouter, Shared, compare, experiment_settings
from trustrag.data import Retriever
from trustrag.demo import MULTI, SINGLE, DemoModel, DemoRouter, DemoVerifier, PASSAGES
from trustrag.demo_view import details, summary
from trustrag.models import ModelError
from trustrag.pipeline import SYSTEMS

ARTICLE = """Lead sentence one. Lead sentence two.
== Early life ==
""" + " ".join(f"Word{i}." for i in range(130)) + """
Second paragraph in early life.
== References ==
Some citation that must be dropped.
== Legacy ==
Legacy text."""


class WikiTests(unittest.TestCase):
    def test_parse_page_accepts_titles_and_wikipedia_urls(self):
        self.assertEqual(wiki.parse_page("Apollo_11"), ("en", "Apollo 11"))
        self.assertEqual(wiki.parse_page("https://de.wikipedia.org/wiki/Marie_Curie"), ("de", "Marie Curie"))
        self.assertEqual(wiki.parse_page("https://en.m.wikipedia.org/wiki/Caf%C3%A9"), ("en", "Café"))
        for bad in ("", "https://example.com/wiki/X", "https://en.wikipedia.org/w/index.php?title=X"):
            with self.assertRaises(wiki.WikiError):
                wiki.parse_page(bad)

    def test_split_passages_drops_reference_sections_and_bounds_length(self):
        passages = wiki.split_passages("Page", ARTICLE, max_words=50)
        text = " ".join(p["text"] for p in passages)
        self.assertNotIn("citation", text)
        self.assertIn("Legacy text.", text)
        self.assertTrue(all(len(p["text"].split()) <= 50 for p in passages))
        self.assertEqual([p["id"] for p in passages], [f"Page#{i}" for i in range(len(passages))])
        self.assertEqual(passages[0]["section"], "")
        self.assertEqual(passages[-1]["section"], "Legacy")
        # No passage mixes two sections.
        self.assertFalse(any("Lead" in p["text"] and "Word0" in p["text"] for p in passages))

    def test_rank_links_keeps_mentioned_pages_in_order_and_skips_self_variants(self):
        text = "Apollo 11 crew: Neil Armstrong and Michael Collins. The Moon."
        links = ["Apollo 11 (film)", "Moon", "Neil Armstrong", "Michael Collins (astronaut)",
                 "Unmentioned Page", "ISBN (identifier)", "Apollo (disambiguation)"]
        self.assertEqual(wiki.rank_links(text, links, 2, "Apollo 11"), ["Moon", "Neil Armstrong"])
        self.assertEqual(wiki.rank_links(text, links, 10, "Apollo 11"),
                         ["Moon", "Neil Armstrong", "Michael Collins (astronaut)"])

    def test_load_corpus_reuses_cached_index(self):
        corpus = {"lang": "en", "title": "Fixture", "url": "u", "revid": 1, "linked_pages": [],
                  "passages": [dict(p, section="") for p in PASSAGES]}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(wiki, "build_corpus", return_value=corpus) as build:
                first, index = wiki.load_corpus("Fixture", directory)
                second, again = wiki.load_corpus("Fixture", directory)
            self.assertEqual(build.call_count, 1)
            self.assertEqual((first, index), (second, again))
            with closing(Retriever(index)) as retriever:
                self.assertEqual(retriever.search("Warsaw city Poland", 1)[0].id, "warsaw")


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        corpus = {"passages": [dict(p, section="") for p in PASSAGES]}
        self.index = wiki.write_index(corpus, self.directory.name)
        self.base = experiment_settings(Path("missing.json"), k=1, threshold=0.5)

    def tearDown(self):
        self.directory.cleanup()

    def run_all(self, question, router):
        with closing(Retriever(self.index)) as retriever:
            return list(compare(question, retriever, DemoModel(), DemoVerifier(), router, self.base))

    def test_all_six_systems_report_traces(self):
        results = self.run_all(MULTI, DemoRouter())
        self.assertEqual([r["system"] for r in results], list(SYSTEMS))
        by = {r["system"]: r for r in results}
        self.assertTrue(all(r["error"] is None for r in results))
        self.assertEqual(by["multi-step"]["trace"]["answer"], "Poland")
        self.assertEqual(by["adaptive"]["trace"]["route"], "multi")
        self.assertEqual(by["trustrag"]["trace"]["reason"], "verified")
        self.assertEqual(by["single-step"]["k"], 0)
        self.assertEqual(by["verifier-only"]["k"], 1)
        # Shared steps agree: verifier-only starts from the single-step draft.
        self.assertEqual(by["verifier-only"]["trace"]["draft"], by["single-step"]["trace"]["draft"])
        json.dumps(results)

    def test_manual_router_and_missing_components(self):
        results = self.run_all(SINGLE, FixedRouter("single"))
        self.assertEqual({r["trace"]["route"] for r in results if r["system"] in ("adaptive", "trustrag")}, {"single"})
        with closing(Retriever(self.index)) as retriever:
            results = list(compare(SINGLE, retriever, DemoModel(), None, None, self.base))
        errors = {r["system"] for r in results if r["error"]}
        self.assertEqual(errors, {"adaptive", "trustrag", "verifier-only"})
        with self.assertRaises(ValueError):
            FixedRouter("sideways")

    def test_shared_calls_run_once_and_replay_errors(self):
        class Flaky:
            calls = 0

            def answer(self, question, evidence):
                self.calls += 1
                raise ModelError("boom")

        target = Flaky()
        shared = Shared(target, ("answer",))
        for _ in range(3):
            with self.assertRaisesRegex(ModelError, "boom"):
                shared.answer("q", ["e"])
        self.assertEqual(target.calls, 1)


class ViewTests(unittest.TestCase):
    def test_summary_escapes_text_and_marks_pending_rows(self):
        result = {"system": "single-step", "error": None, "wall_ms": 1200,
                  "trace": {"route": "single", "answer": "<b>x</b>", "draft": "<b>x</b>", "reason": "answered",
                            "searches": [{"phase": "initial", "query": "q", "ids": ["a"], "new_ids": ["a"]}],
                            "calls": {"draft": 1, "retrieve": 1}, "correction_rounds": 0,
                            "contexts": [{"id": "a", "text": "Wikipedia Title: T\n<script>"}], "verifications": []}}
        html = summary([result], ["x"], ["trustrag"])
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", html)
        self.assertNotIn("<b>x</b>", html)
        self.assertIn("running…", html)
        self.assertIn("TrustRAG", html)
        rendered = details([result], {"a": {"section": "Intro"}})
        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn("Intro", rendered)


if __name__ == "__main__":
    unittest.main()
