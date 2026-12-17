"""The three base strategies (Adaptive-RAG's A / B / C)."""
import time
from .config import MAX_CTX
from .retriever import dedupe


def run_direct(q, retriever, gen):
    t = time.perf_counter()
    ans = gen.answer_direct(q)
    return {"answer": ans, "passages": [], "retrieval_steps": 0, "generation_calls": 1,
            "latency": time.perf_counter() - t}


def run_single(q, retriever, gen):
    t = time.perf_counter()
    passages = retriever.retrieve(q, k=MAX_CTX)
    ans = gen.answer(q, passages)
    return {"answer": ans, "passages": passages, "retrieval_steps": 1, "generation_calls": 1,
            "latency": time.perf_counter() - t}


def run_multi(q, retriever, gen, max_steps=3):
    """Iterative retrieval (IRCoT-lite): answer, append the answer to the query, retrieve again."""
    t = time.perf_counter()
    ctx, query, prev, steps = [], q, None, 0
    for _ in range(max_steps):
        ctx = dedupe(retriever.retrieve(query, k=3) + ctx)[:MAX_CTX]   # newest evidence first
        ans = gen.answer(q, ctx)
        steps += 1
        if ans == prev:                                                # converged
            break
        prev, query = ans, f"{q} {ans}"
    return {"answer": ans, "passages": ctx, "retrieval_steps": steps, "generation_calls": steps,
            "latency": time.perf_counter() - t}


STRATEGIES = {"no_retrieval": run_direct, "single_step": run_single, "multi_step": run_multi}
