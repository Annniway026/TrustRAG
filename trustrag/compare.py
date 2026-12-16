"""Run all six systems on one question for the web demo and its precomputed examples."""

import copy
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from .models import ModelError
from .pipeline import SYSTEMS, VERIFYING, Settings, Trace, run

ROUTES = ("direct", "single", "multi")


class Shared:
    """Memoize model, router and verifier calls across the six systems of one question.

    Systems that share a step (single-step and verifier-only drafts, adaptive and the fixed system it
    routes to, the TrustRAG draft) then show identical text, as they would with deterministic decoding,
    and the step runs once. Errors are cached too so every system reports the same failure.
    """

    def __init__(self, target, methods):
        self._target = target
        self._methods = set(methods)
        self._cache = {}
        self.metadata = getattr(target, "metadata", None)

    def __getattr__(self, name):
        attribute = getattr(self._target, name)
        if name not in self._methods:
            return attribute

        def call(*args):
            key = (name, json.dumps(args, ensure_ascii=False, sort_keys=True, default=repr))
            if key not in self._cache:
                try:
                    self._cache[key] = (True, attribute(*args))
                except (ModelError, RuntimeError, ValueError, KeyError) as error:
                    self._cache[key] = (False, error)
            ok, value = self._cache[key]
            if not ok:
                raise value
            return copy.deepcopy(value)
        return call


class FixedRouter:
    """Stand-in when no trained classifier is available: the user picks the route by hand."""

    def __init__(self, route):
        if route not in ROUTES:
            raise ValueError(f"Route must be one of {ROUTES}.")
        self.fixed = route
        self.metadata = {"protocol": "manual", "route": route}

    def route(self, question):
        return self.fixed


def experiment_settings(config_path="configs/experiment.json", k=2, threshold=0.5):
    """Retrieval settings from the experiment config so the demo matches the evaluated systems."""
    retrieval = {}
    path = Path(config_path)
    if path.is_file():
        retrieval = json.loads(path.read_text(encoding="utf-8")).get("retrieval", {})
    return Settings(
        system="adaptive", top_k=retrieval.get("top-k", 15), max_hops=retrieval.get("max-hops", 10),
        max_context_chars=retrieval.get("context-chars", 18000), k=k, threshold=threshold,
        multi_top_k=retrieval.get("multi-top-k", 6), max_paragraphs=retrieval.get("max-paragraphs", 15),
    )


def compare(question, retriever, model, verifier, router, base, systems=SYSTEMS):
    """Yield one result per system as soon as it finishes, so the page can fill in progressively."""
    model = Shared(model, ("reason", "answer", "claims", "repair_query", "revise"))
    verifier = Shared(verifier, ("scores",)) if verifier is not None else None
    router = Shared(router, ("route",)) if router is not None else None
    for system in systems:
        settings = replace(base, system=system, k=base.k if system in VERIFYING else 0,
                           threshold=base.threshold if system in VERIFYING else 0.0)
        trace = Trace()
        start = perf_counter()
        error = None
        try:
            if system in VERIFYING and verifier is None:
                raise ModelError("The MiniCheck verifier is not loaded.")
            if system in ("adaptive", "trustrag") and router is None:
                raise ModelError("No complexity classifier is loaded; choose a manual route.")
            run(question, settings, retriever, model, verifier, trace, router)
        except (ModelError, RuntimeError, ValueError, KeyError) as failure:
            error = f"{type(failure).__name__}: {failure}"
        yield {"system": system, "k": settings.k, "threshold": settings.threshold,
               "trace": trace.record(), "error": error, "wall_ms": round((perf_counter() - start) * 1000)}


def load_backend(backend, model_name=None, base_url=None, timeout=120, max_tokens=350, model_version=None,
                 max_input_tokens=6000, device="auto", dtype="auto", prompts="hotpotqa",
                 minicheck="roberta-large", cache_dir=".checkpoints", classifier=None):
    """Return (model, verifier, router, metadata); router is None when no classifier checkpoint exists."""
    from .adaptive import ComplexityClassifier

    if backend == "fixture":
        from .demo import DemoModel, DemoRouter, DemoVerifier
        return DemoModel(), DemoVerifier(), DemoRouter(), {"backend": "fixture", "model": "scripted fixture"}
    if backend == "flan-t5":
        from .flan_t5 import FlanT5Model
        model = FlanT5Model(model_name, model_version, cache_dir, max_tokens, max_input_tokens, device, dtype, prompts)
    elif backend == "chat-completions":
        from .models import ChatModel
        model = ChatModel(base_url, model_name, timeout, max_tokens)
    else:
        raise ValueError(f"Unknown backend {backend!r}.")
    from .models import MiniCheckVerifier
    try:
        verifier = MiniCheckVerifier(minicheck, cache_dir)
    except ValueError as error:
        if "offload" not in str(error):
            raise
        # MiniCheck loads with device_map="auto"; on CPU, low free RAM makes accelerate offload to disk.
        raise ModelError("Not enough free RAM to load MiniCheck on CPU (about 3 GB needed); "
                         "close other programs or use a GPU runtime.") from error
    router = None
    if classifier and Path(classifier).is_dir():
        router = ComplexityClassifier(classifier, device)
    metadata = {"backend": backend, "model": model_name, "minicheck": minicheck,
                "classifier": router.metadata if router else None}
    if backend == "flan-t5":
        metadata.update(prompts=prompts, **{key: model.metadata[key] for key in ("model_version", "device", "dtype")})
    return model, verifier, router, metadata
