"""Step 6: build every system's final output on the TEST split from the saved strategy results.
Systems: no_retrieval, single_step (= Standard RAG), multi_step, adaptive_rag (router only),
trustrag_K0..K3 (router + verify/correct), verifier_only_K0..K3 (single_step + verify/correct, no router)."""
import argparse
import json
import time
from tqdm import tqdm
from trustrag.claims import extract_claim
from trustrag.config import DATASETS, MAX_K, RESULTS_DIR, load_tau
from trustrag.retriever import BM25Retriever
from trustrag.strategies import STRATEGIES


def process(rec, retriever, gen, verifier, corrector, router):
    q = rec["question"]
    passages = lambda s: [retriever.passages[i] for i in rec[s]["passage_ids"]]
    systems = {}

    # Baselines. Their evidence support is measured here and is NOT counted in their cost.
    for name in STRATEGIES:
        ps = passages(name)
        support = None
        if ps:
            claim = extract_claim(gen, q, rec[name]["answer"])
            support = float(verifier.prob(claim, ps) >= verifier.tau)
        systems[name] = {"answer": rec[name]["answer"], "abstained": False, "support": support,
                         "retrieval_steps": rec[name]["retrieval_steps"],
                         "llm_calls": rec[name]["generation_calls"], "latency": rec[name]["latency"]}

    # Adaptive-RAG = the strategy chosen by the router (plus the router's own time).
    t = time.perf_counter()
    route = router.predict([q])[0]
    systems["adaptive_rag"] = {**systems[route], "latency": systems[route]["latency"] + time.perf_counter() - t}

    # TrustRAG (router start) and verifier-only ablation (single-step start, no router).
    for prefix, start in (("trustrag", route), ("verifier_only", "single_step")):
        trace = corrector.run(q, rec[start]["answer"], passages(start))
        for k in range(MAX_K + 1):
            s = trace[min(k, len(trace) - 1)]
            systems[f"{prefix}_K{k}"] = {
                "answer": s["answer"] if s["supported"] else "",
                "abstained": not s["supported"],
                "support": 1.0 if s["supported"] else None,     # 1.0 by construction when answered
                "retrieval_steps": rec[start]["retrieval_steps"] + s["retrieval_steps"],
                "llm_calls": rec[start]["generation_calls"] + s["generation_calls"]
                             + s["claim_calls"] + s["verify_calls"],
                "latency": rec[start]["latency"] + s["extra_latency"]}
    return {"id": rec["id"], "dataset": rec["dataset"], "question": q, "golds": rec["golds"],
            "route": route, "systems": systems}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from trustrag.generator import Generator
    from trustrag.verifier import Verifier
    from trustrag.corrector import TrustRAGCorrector
    from trustrag.router import load_router

    gen, verifier, router = Generator(), Verifier(tau=load_tau()), load_router()
    print("tau =", verifier.tau)

    for ds in args.datasets:
        src = RESULTS_DIR / "test" / f"{ds}_strategies.jsonl"
        out = RESULTS_DIR / "test" / f"{ds}_final.jsonl"
        done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
        retriever = BM25Retriever(ds)
        corrector = TrustRAGCorrector(retriever, gen, verifier)
        records = [json.loads(l) for l in open(src, encoding="utf-8")][:args.limit]
        with open(out, "a", encoding="utf-8") as f:
            for rec in tqdm(records, desc=ds):
                if rec["id"] in done:
                    continue
                f.write(json.dumps(process(rec, retriever, gen, verifier, corrector, router),
                                   ensure_ascii=False) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
