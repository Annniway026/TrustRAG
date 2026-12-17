import time
from .claims import extract_claim
from .config import MAX_CTX, MAX_K
from .retriever import dedupe


class TrustRAGCorrector:
    """Verify-and-correct loop. run() returns a TRACE: one state per round, so a single run gives
    the result for every K <= max_k (K=0 verify only; K=r after r correction rounds)."""

    def __init__(self, retriever, generator, verifier, max_k=MAX_K):
        self.retriever, self.gen, self.verifier, self.max_k = retriever, generator, verifier, max_k

    def run(self, question, answer, passages):
        t0 = time.perf_counter()
        cnt = {"retrieval_steps": 0, "generation_calls": 0, "claim_calls": 0, "verify_calls": 0}
        trace = []
        for r in range(self.max_k + 1):
            claim = extract_claim(self.gen, question, answer)
            cnt["claim_calls"] += 1
            prob = self.verifier.prob(claim, passages)
            cnt["verify_calls"] += 1 if passages else 0
            supported = prob >= self.verifier.tau
            trace.append({"round": r, "answer": answer, "supported": supported, "confidence": prob,
                          "extra_latency": time.perf_counter() - t0, **cnt})
            if supported or r == self.max_k:
                break
            # Unsupported -> gather more evidence with 3 queries, fuse with RRF, regenerate.
            queries = [question, claim, f"{question} {answer}"]
            new = self.retriever.retrieve_multi(queries, k=MAX_CTX)
            cnt["retrieval_steps"] += len(queries)
            merged = dedupe(new + passages)[:MAX_CTX]
            if [p["id"] for p in merged] == [p["id"] for p in passages]:
                break                                        # no new evidence -> stop
            passages = merged
            answer = self.gen.answer(question, passages)
            cnt["generation_calls"] += 1
        return trace
