# TrustRAG

TrustRAG is a research prototype for comparing question-answer quality, evidence support, and inference cost across fixed retrieval, adaptive retrieval, and adaptive retrieval with verification and correction.

## Run the offline smoke test

From the project directory, run these commands with Python 3.10 or newer and SQLite FTS5.

    python -m trustrag demo
    python -m trustrag report --db runs/demo.db
    python -m trustrag export --db runs/demo.db --output runs/demo-predictions.jsonl

The demo uses four deterministic fixtures, a real SQLite BM25 index, and scripted stand-ins for the chat model and verifier. It exercises direct, single-step, and multi-step retrieval paths, correction with fresh evidence, and abstention. Its metrics are smoke-test results.

## Prepare pilot data

[Adaptive-RAG upstream setup](https://github.com/starsuzi/Adaptive-RAG) provides processed evaluation questions and links to the source retriever corpora. Use an independently prepared development or pilot split for configuration selection. Reserve separate question IDs for final evaluation. The runner reads question JSONL with either a normalized record or the upstream `question_id` / `answers_objects` fields. Upstream span entries are treated as answer aliases.

    {"id":"sample-1","question":"Which city is the capital of France?","answers":["Paris"]}

To normalize a processed split:

    python -m trustrag normalize --input data/processed_data/nq/dev_500_subsampled.jsonl --output data/nq-pilot.jsonl

The index builder reads normalized passage JSONL or DPR TSV with `id`, `title`, and `text` columns. JSONL and TSV can also be gzip-compressed. Keep gold evidence and question-specific labels out of the supplied index. The multi-hop importers assemble shared corpora by reading passage text from the supplied dataset collections and ignoring supporting-fact flags.

| Dataset argument | Index source |
|---|---|
| squad, nq, triviaqa | DPR Wikipedia passages TSV, shared index |
| hotpotqa | Wikipedia abstract shards, `--corpus-format hotpotqa` |
| 2wikimultihopqa | Raw JSON splits, `--corpus-format 2wikimultihopqa` |
| musique | Raw MuSiQue JSONL corpus collections, `--corpus-format musique` |

Use the upstream dataset directories and split files corresponding to each benchmark. Upstream names TriviaQA `trivia`. Record which releases and splits supplied each index. Full Wikipedia indexing requires substantial disk space and time. Use a smaller, documented collection for a first integration check.

    python -m trustrag index --corpus data/psgs_w100.tsv.gz --output data/wiki.db
    python -m trustrag index --corpus data/hotpotqa/wikpedia-paragraphs --corpus-format hotpotqa --output data/hotpotqa.db
    python -m trustrag index --corpus data/2wiki/train.json data/2wiki/dev.json data/2wiki/test.json --corpus-format 2wikimultihopqa --output data/2wiki.db
    python -m trustrag index --corpus data/musique/musique_ans_v1.0_train.jsonl data/musique/musique_ans_v1.0_dev.jsonl data/musique/musique_ans_v1.0_test.jsonl data/musique/musique_full_v1.0_train.jsonl data/musique/musique_full_v1.0_dev.jsonl data/musique/musique_full_v1.0_test.jsonl --corpus-format musique --output data/musique.db

## Connect real models and run the pilot

Create a model environment using a Python version supported by PyTorch and the evaluator dependencies. Python 3.11 is a starting point. Install [MiniCheck](https://github.com/Liyan06/MiniCheck) using its documented setup, including the needed PyTorch build and access to model weights. For experiment reproduction, record the exact dependency versions and model checkpoint. Install NLTK tokenizer resources if required by the MiniCheck environment.

    python -m pip install "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"
    python -m nltk.downloader punkt punkt_tab

Start a chat-completions-compatible server and use its base URL, including `/v1` when the server requires it. Set `TRUSTRAG_API_KEY` in the environment for authenticated servers. This adapter expects JSON for routing, answers, claims, and search queries. Use the same server, model, and configuration across variants. The default MiniCheck checkpoint name is `flan-t5-large`.

    python -m trustrag run --dataset nq --split pilot --questions data/nq-pilot.jsonl --index data/wiki.db --output runs/pilot.db --model YOUR_MODEL --model-version YOUR_CHECKPOINT --base-url http://127.0.0.1:11434/v1 --sample 30 --seed 42 --k 0 1 2 --threshold 0.4 0.5 0.6

Repeat for HotpotQA with its processed split and index. To check the model server independently of MiniCheck, start with `--systems single-step`. The default matrix contains no retrieval, single-step (Standard RAG), fixed multi-step, adaptive, and TrustRAG. The router-only comparison is `adaptive`. Add `verifier-only` via `--systems` to check fixed single-step retrieval with the verification and correction loop. The adaptive baseline uses the same prompt-based three-way router as TrustRAG. The upstream paper uses a trained classifier and its own IRCoT and retrieval stack. Label project figures accordingly.

Each question is committed to the experiment database as it completes. Repeat the same command to resume, using the same index, question set, and code. Add `--retry-errors` to retry failed questions. Each system's manifest stores the selected question IDs, model name and version, threshold, correction budget, corpus identity, and source-code digest. Use one process per database for long calls. The database contains question and evidence text.

## Interpret the report

- `K` bounds correction attempts after the initial verification. At `K=0`, an unverified draft produces a refusal. For direct answers, absent evidence triggers a correction search when budget is available.
- MiniCheck receives the same joined evidence window available to the answer generator. Its internal windowing can affect whether multi-passage evidence is assessed together. The window is bounded by characters in this implementation. Use the development pilot to check support scores against manual labels.
- EM and F1 use an English SQuAD-style normalization and the best answer alias. Acc checks for a complete normalized alias as a contiguous token span. The current scorer uses a shared rubric across datasets and has not been cross-validated against each dataset's official scorer. Successful requests, including refusals, enter the score denominator. Infrastructure failures and incomplete rows have separate counts.
- The report includes chat calls, MiniCheck verifier requests, verified claim counts, retrievals, paired latency relative to single-step, and paired answer changes versus adaptive. A retrieve-and-generate step requires both operations. A revision that uses existing evidence contributes a model call but no retrieve-and-generate step.
- RAGAS faithfulness runs offline and scores answers with actual retrieved context. The report shows eligible, scored, and answered-without-context counts. Use the same judge ID for all systems.

    python -m pip install -r requirements-ragas.txt
    python -m trustrag faithfulness --db runs/pilot.db --base-url http://127.0.0.1:11434/v1 --model YOUR_JUDGE --model-version YOUR_JUDGE_CHECKPOINT
    python -m trustrag report --db runs/pilot.db --judge-id JUDGE_ID
    python -m trustrag export --db runs/pilot.db --output runs/pilot-predictions.jsonl

Set `TRUSTRAG_JUDGE_API_KEY` for an authenticated judge endpoint. Incomplete scoring can be resumed with the same judge configuration. Judge calls are excluded from online pipeline cost. See the [RAGAS faithfulness specification](https://docs.ragas.io/en/v0.2.15/concepts/metrics/available_metrics/faithfulness/).
