# TrustRAG: preliminary study

Smaller implementation used to study K and tau (report Section III(a)).
The committed results use 100 test questions per dataset (`--limit 100`).
Some strategy files hold extra questions; the summaries use the `*_final.jsonl` files only.

Evidence-aware adaptive retrieval + self-correction for QA (extends Adaptive-RAG).
Six datasets: SQuAD, NQ, TriviaQA, MuSiQue, HotpotQA, 2WikiMultiHopQA (500 dev + 500 test questions each).

## Setup
```bash
pip install -r requirements.txt     # needs a GPU for sensible speed; CPU works but is slow
python prepare_data.py              # downloads and extracts the datasets
python smoke_test.py                # checks the pipeline with fake models (no model downloads)
```
If installing MiniCheck changes your `transformers` version and something breaks, reinstall a
recent `transformers` afterwards.

## Run order
| # | Command | What it does |
|---|---------|--------------|
| 1 | `python prepare_data.py` | Extracts the datasets (from `data/processed_data.tar.gz`, downloads it if missing), prints sizes |
| 2 | `python run_strategies.py --split dev` | no-retrieval / single-step / multi-step on the DEV questions |
| 3 | `python train_router.py` | Trains the router on dev labels -> `models/router.pkl` |
| 4 | `python tune_tau.py` | Picks the verifier threshold on dev -> `models/tau.json` |
| 5 | `python run_strategies.py --split test` | Same three strategies on the TEST questions |
| 6 | `python run_trustrag.py` | Adaptive-RAG, TrustRAG (K=0..3) and the verifier-only ablation on test |
| 7 | `python summarize.py` | Tables -> `results/summary_macro.csv`, `results/summary_per_dataset.csv` |

Add `--limit 20` to steps 2, 5, 6 (and `--per-dataset 10` to step 4) for a quick trial first.
Steps 2, 5 and 6 append to JSONL files, so you can stop and re-run and they resume.
Optional: `python check_retrieval.py` prints BM25 recall (useful for the retrieval section of the report).

## Systems in the results
`no_retrieval`, `single_step` (= Standard RAG), `multi_step`, `adaptive_rag` (router only),
`trustrag_K0..K3` (router + verify/correct; K0 = verify and abstain, no correction),
`verifier_only_K0..K3` (always single-step + verify/correct, no router).
One correction run is recorded per question and reused for every K, so the K ablation costs nothing extra.

## Files
- `trustrag/data.py` loading + per-dataset corpus; `retriever.py` BM25 + RRF; `generator.py` FLAN-T5
- `trustrag/strategies.py` the 3 base strategies; `router.py` classifier
- `trustrag/claims.py` question+answer -> claim; `verifier.py` MiniCheck; `corrector.py` the TrustRAG loop
- `trustrag/metrics.py` EM / F1 / Acc

## Design choices to state in the report
- **Data**: Adaptive-RAG's released `processed_data` (500 dev for training the router and tuning tau,
  500 test for evaluation). Each dataset's corpus is the pool of paragraphs from its own questions
  (the paper used full Wikipedia for the single-hop sets). Gold-paragraph labels are never used by the systems.
- **Generator**: FLAN-T5-large (change `GENERATOR_MODEL` in `config.py`; the paper used larger models).
- **Multi-step retrieval**: iterative loop (answer -> append to query -> retrieve again, max 3 steps), a simplified IRCoT.
- **Router**: TF-IDF + logistic regression (the paper trains a T5-large classifier). Label = cheapest strategy
  that answered the dev question correctly, else the dataset default.
- **Claims**: one statement per (question, answer), written by FLAN-T5 with a 3-shot prompt. Short-answer QA has no
  multi-sentence answers, so there is nothing further to split.
- **Verifier**: MiniCheck-Flan-T5-Large on the claim vs. the concatenated evidence; threshold tau tuned on dev.
  MiniCheck chunks long evidence, so a claim needing facts from two different chunks can be under-supported.
- **Correction**: if unsupported, retrieve with 3 queries (question, claim, question+answer), fuse with RRF,
  regenerate, re-verify; stop at K rounds or when no new evidence is found, then abstain.
- **Metrics**: EM, F1, Acc (gold contained in prediction), abstention rate, Acc/F1 on answered questions only,
  evidence-support rate (MiniCheck), retrieval steps, LLM calls (generation + claim conversion + MiniCheck),
  latency relative to single-step. An abstention counts as wrong in EM/F1/Acc.
- **Not RAGAS**: the faithfulness number is a MiniCheck evidence-support rate. For TrustRAG it is 1.0 on answered
  questions by construction, so judge TrustRAG's factuality by `Acc_answered` / `F1_answered` and compare
  against the baselines' support rate. Say this explicitly in the report.
