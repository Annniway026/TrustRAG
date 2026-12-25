"""Execute retrieval baselines and TrustRAG with per-stage tracing."""

from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter
import re

from .models import main_claims, validate_claims

SYSTEMS = ("no-retrieval", "single-step", "multi-step", "adaptive", "trustrag", "verifier-only")
FIXED_ROUTES = {"no-retrieval": "direct", "single-step": "single", "multi-step": "multi",
                "verifier-only": "single"}
VERIFYING = {"trustrag", "verifier-only"}


@dataclass(frozen=True)
class Settings:
    system: str
    top_k: int
    max_hops: int
    max_context_chars: int
    k: int
    threshold: float
    multi_top_k: int = 6
    max_paragraphs: int = 15


@dataclass
class Trace:
    route: str | None = None
    draft: str | None = None
    answer: str | None = None
    reason: str | None = None
    contexts: list[dict] = field(default_factory=list)
    searches: list[dict] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    retrieval_stop: str | None = None
    verifications: list[dict] = field(default_factory=list)
    calls: Counter = field(default_factory=Counter)
    stage_ms: Counter = field(default_factory=Counter)
    correction_rounds: int = 0
    retrieve_generate_steps: int = 0

    def call(self, component, function, *args):
        self.calls[component] += 1
        start = perf_counter()
        try:
            return function(*args)
        finally:
            self.stage_ms[component] += (perf_counter() - start) * 1000

    def record(self):
        result = vars(self).copy()
        result["calls"] = dict(self.calls)
        result["stage_ms"] = dict(self.stage_ms)
        return result


def context_window(passages, budget):
    contexts = []
    for passage in passages:
        paragraph = " ".join(passage.text.split(" ")[:350]).strip()
        text = paragraph if paragraph.startswith("Wikipedia Title: ") else f"Wikipedia Title: {passage.title}\n{paragraph}"
        remainder = budget - (2 if contexts else 0)
        if remainder <= 0:
            break
        text = text[:remainder]
        contexts.append({"id": passage.id, "text": text})
        budget = remainder - len(text)
    return contexts


def context_text(contexts):
    return [passage["text"] for passage in contexts]


def query_key(query):
    return " ".join(query.rstrip(" ?.!").casefold().split())


def search(retriever, query, passages, settings, trace, phase, top_k=None):
    results = trace.call("retrieve", retriever.search, query, top_k or settings.top_k)
    previous_ids = {passage.id for passage in passages}
    new_passages = [passage for passage in results if passage.id not in previous_ids]
    trace.searches.append({"phase": phase, "query": query, "ids": [p.id for p in results],
                           "new_ids": [p.id for p in new_passages]})
    return new_passages


def factual_query(question, sentences):
    # Same filtering as upstream ircot.is_reasoning_sentence.
    factual = [s for s in sentences if not s.lower().startswith(
        ("thus ", "thus,", "so ", "so,", "that is,", "therefore", "hence"))
        and not re.match(r"(.*)(\d[\d,]*\.?\d+|\d+) ([+-]) (\d[\d,]*\.?\d+|\d+) = (\d[\d,]*\.?\d+|\d+)(.*)", s)]
    return factual[-1].strip() if factual and factual[-1].strip() else question


def run(question, settings, retriever, model, verifier, trace, router=None):
    system = settings.system
    if system in FIXED_ROUTES:
        trace.route = FIXED_ROUTES[system]
    elif router is None:
        raise ValueError(f"{system} requires the fine-tuned Adaptive-RAG complexity classifier.")
    else:
        trace.route = trace.call("router", router.route, question)
    passages = []
    queries = []
    if trace.route == "single":
        queries.append(question)
        passages = search(retriever, question, passages, settings, trace, "initial")[:settings.max_paragraphs]
    if trace.route == "multi":
        for _ in range(settings.max_hops):
            query = factual_query(question, trace.reasoning)
            queries.append(query)
            added = search(retriever, query, passages, settings, trace, "initial", settings.multi_top_k)
            passages = (passages + added)[:settings.max_paragraphs]
            contexts = context_window(passages, settings.max_context_chars)
            sentence = trace.call("reasoning", model.reason, question, context_text(contexts), trace.reasoning)
            trace.reasoning.append(sentence or "")
            trace.retrieve_generate_steps += 1
            if not sentence or re.match(r".* answer is:? (.*)\.?", sentence):
                trace.retrieval_stop = "answer_marker" if sentence else "empty_reasoning"
                break
        else:
            trace.retrieval_stop = "max_sentences"

    trace.contexts = context_window(passages, settings.max_context_chars)
    if trace.route == "single":
        trace.retrieve_generate_steps += 1
    evidence = None if trace.route == "direct" else context_text(trace.contexts)
    trace.draft = trace.call("draft", model.answer, question, evidence)
    if system not in VERIFYING:
        trace.answer = trace.draft
        trace.reason = "answered" if trace.answer else "generator_abstained"
        return
    verify_and_correct(question, settings, retriever, model, verifier, trace, passages, queries)


def verify(question, answer, contexts, settings, model, verifier, trace):
    claims = (trace.call("claim_conversion", model.claims, question, answer, context_text(contexts))
              if answer else [])
    if answer:
        claims = validate_claims(claims)
    texts = [item["claim"] for item in claims]
    if claims and contexts:
        scores = trace.call("verifier", verifier.scores, texts, context_text(contexts))
        trace.calls["claims_scored"] += len(claims)
    else:
        scores = [None] * len(claims)
    checked = [
        {"claim": item["claim"], "role": item["role"], "score": score,
         "supported": score is not None and score >= settings.threshold}
        for item, score in zip(claims, scores, strict=True)
    ]
    trace.verifications.append({
        "round": trace.correction_rounds, "answer": answer, "claims": checked,
        "passage_ids": [p["id"] for p in contexts],
        "status": "no_answer" if answer is None else "checked" if contexts else "no_evidence",
    })
    # Only main claims gate acceptance and drive repair; condition claims are recorded for analysis.
    return main_claims([item for item in checked if not item["supported"]])


def verify_and_correct(question, settings, retriever, model, verifier, trace, passages, queries):
    candidate = trace.draft
    stalled = False
    while True:
        unsupported = verify(question, candidate, trace.contexts, settings, model, verifier, trace)
        if candidate and not unsupported:
            trace.answer = candidate
            trace.reason = "verified"
            return
        if stalled:
            trace.reason = "no_progress"
            return
        if trace.correction_rounds >= settings.k:
            trace.reason = "budget_exhausted"
            return
        query = trace.call(
            "repair_query", model.repair_query, question, candidate, unsupported, context_text(trace.contexts), queries
        )
        should_search = bool(query and query_key(query) not in set(map(query_key, queries)))
        added = []
        if should_search:
            queries.append(query)
            added = search(retriever, query, passages, settings, trace, "correction")
        if not added and not trace.contexts:
            trace.reason = "no_evidence"
            return
        trace.correction_rounds += 1
        passages = added + passages
        contexts = context_window(passages, settings.max_context_chars)
        revised = trace.call("revise", model.revise, question, candidate, unsupported, context_text(contexts))
        stalled = revised == candidate and contexts == trace.contexts
        trace.contexts = contexts
        candidate = revised
        if should_search:
            trace.retrieve_generate_steps += 1
