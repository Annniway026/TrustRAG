"""Score saved answers with an independent RAGAS judge."""

import importlib.metadata
import math
import os

from .experiment import encode, faithfulness_input, fingerprint, load_runs


def score_runs(conn, ids, base_url, model, model_version):
    try:
        from langchain_openai import ChatOpenAI
        from ragas.dataset_schema import SingleTurnSample
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness
    except ImportError as error:
        raise ValueError("Install the optional evaluator dependencies from requirements-ragas.txt.") from error
    metadata = {
        "metric": "ragas-faithfulness",
        "ragas": importlib.metadata.version("ragas"),
        "langchain_openai": importlib.metadata.version("langchain-openai"),
        "base_url": base_url,
        "model": model,
        "model_version": model_version,
    }
    judge_id = fingerprint(metadata)
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS judges (id TEXT PRIMARY KEY, metadata TEXT NOT NULL)")
        conn.execute("INSERT OR IGNORE INTO judges VALUES (?, ?)", (judge_id, encode(metadata)))
    llm = ChatOpenAI(
        base_url=base_url, model=model, temperature=0, timeout=120, max_retries=0,
        api_key=os.environ.get("TRUSTRAG_JUDGE_API_KEY") or "local",
    )
    scorer = Faithfulness(llm=LangchainLLMWrapper(llm))
    saved = skipped = invalid = 0
    for _, _, rows in load_runs(conn, ids):
        for row in rows:
            if row["error"] or not row["answer"] or not row["contexts"]:
                continue
            sample = faithfulness_input(row)
            input_id = fingerprint(sample)
            exists = conn.execute(
                "SELECT 1 FROM faithfulness WHERE input_id = ? AND judge_id = ?", (input_id, judge_id)
            ).fetchone()
            if exists:
                skipped += 1
                continue
            score = float(scorer.single_turn_score(SingleTurnSample(**sample)))
            if not math.isfinite(score) or not 0 <= score <= 1:
                invalid += 1
                continue
            with conn:
                conn.execute("INSERT OR IGNORE INTO faithfulness VALUES (?, ?, ?)", (input_id, judge_id, score))
            saved += 1
    return {"judge_id": judge_id, "saved": saved, "reused": skipped, "invalid": invalid, **metadata}
