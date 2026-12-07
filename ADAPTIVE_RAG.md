# Adaptive-RAG alignment

Reference: [starsuzi/Adaptive-RAG](https://github.com/starsuzi/Adaptive-RAG), commit `0c88670af8707667eb5c1163151bb5ce61b14acb`.

## Implemented behavior

| Component | Current implementation | Official reference |
|---|---|---|
| Router | Separate fine-tuned T5; raw question, 384 input tokens, greedy A/B/C generation; A=zero, B=single, C=multi | `classifier/utils.py`, `classifier/run_classifier.py` |
| Silver labels | Run all three baselines on dev; select cheapest exact-correct route A > B > C; omit questions all three miss | `classifier/preprocess/preprocess_utils.py::label_complexity` |
| Binary labels | Optional upstream raw-training examples, at most 400 per dataset; B for single-hop, C for multi-hop; silver overrides binary | `preprocess_binary_train.py`, `concat_binary_silver_train.py` |
| Single retrieval | 15 BM25 hits, one final QA call | `run.py::instantiation_schemes[oner_qa]` |
| Multi retrieval | 6 BM25 hits per step, accumulate at most 15 paragraphs, generate one reasoning sentence, use latest factual sentence for next retrieval | `commaqa/inference/ircot.py`, `ircot_qa` configs |
| Multi stopping | Answer marker, empty sentence, or 10 generated sentences; then a separate final QA call over evidence | `StepByStepExitControllerParticipant` |
| QA prompts | Official FLAN-T5 prompt set 1, one distractor, ordered 15 demonstrations; discard whole demonstrations from front when necessary | `run.py`, `prompts/`, `fit_prompt_into_given_limit` |
| Evidence format | `Wikipedia Title: ...`, at most 350 words per paragraph | `ircot.py::para_to_text` |
| TrustRAG | Same classifier and initial retrieval/QA as Adaptive, then existing claim verification/correction | Project extension |

Repeated queries and steps without newly retrieved paragraphs do **not** terminate IRCoT. Conclusions starting with thus/so/therefore/hence and arithmetic sentences are filtered from retrieval queries, as upstream does. `reasoning`, `retrieval_stop`, searches, calls and timings are saved in each trace. Reasoning calls are included in cost reports.

The older prompt-based router (the generator choosing direct/single/multi) and the LLM-written follow-up query multi-step loop have been removed. Adaptive and TrustRAG runs require the fine-tuned classifier and fail before loading the generator if its checkpoint is absent; the QA model is never used as the router.

## Train or import the classifier before adaptive experiments

The following commands use `configs/experiment.json`. For a reduced run use `--config configs/experiment-reduced.json` and replace the root with `runs/experiment-reduced-adaptive-rag`.

```bash
python -m spacy download en_core_web_sm

# 3 strategies x 500 dev questions x 6 datasets; no classifier required yet.
python -m scripts.run_experiment --phase router-train
python -m scripts.run_experiment --phase router-train --execute

# Silver labels; final question files are read ONLY to exclude overlaps.
python -m scripts.prepare_classifier --root runs/experiment-adaptive-rag/router-train

# Train once, then share the SAME classifier checkpoint across all dataset sessions.
# Set T5_REVISION to the chosen immutable google-t5/t5-large commit.
python -m scripts.train_classifier --revision T5_REVISION --epochs 20

python -m scripts.run_experiment --phase pilot --execute
```

To match the official binary+silver recipe, run upstream `classifier/preprocess/preprocess_binary_train.py` on its raw **train** splits, and pass its `total_data_train.json` to `scripts.prepare_classifier --binary PATH`. This also preserves the upstream Natural Questions overlap filtering. The local merge additionally excludes final questions and duplicate silver questions by text. Without `--binary`, the manifest explicitly says `silver-only`; do not describe that run as binary+silver.

**Official-data shortcut (chosen for the current timeline).** Our dev/final files are upstream's `dev_500_subsampled` / `test_subsampled`, so the official classifier data uses the same split. `data/classifier/official-flan_t5_xl-binary_silver.json` (3,692 rows, from upstream `data.tar.gz`) was checked: 0 text/ID overlap with final; its 1,292 silver rows are exactly our dev questions. This skips the router-train phase:

```bash
python -m scripts.train_classifier --train data/classifier/official-flan_t5_xl-binary_silver.json --revision T5_REVISION --epochs 20 --micro-batch-size 8
```

Report it as a deviation: the silver labels come from the official full-corpus Elasticsearch runs, not our reduced corpus. Never use upstream `silver/valid.json`; it is built from the test questions (= our final).

Alternatively place a previously trained compatible T5 classifier (model, tokenizer, configuration files) at `.checkpoints/adaptive-classifier`, or set `adaptive.classifier-checkpoint` in the config. An untrained T5 checkpoint is not a valid experimental classifier. Official training JSON arrays can also be passed directly to `scripts.train_classifier --train PATH`; responsibility for split provenance then belongs to that imported file.

Training defaults follow upstream T5-large, AdamW with zero weight decay, LR=3e-5, effective batch=32, 384 input tokens and a linear scheduler without warmup. Microbatch accumulation defaults to 1 to reduce memory. Twenty epochs are fixed in advance. Upstream sweeps 15/20/25/30/35 epochs and validates on silver test labels; **this pipeline does not select checkpoints on final/test labels**. If choosing epochs, use a separate development holdout and exclude it from training.

## Reproducibility and remaining differences

The default output roots are now `runs/experiment-adaptive-rag` and `runs/experiment-reduced-adaptive-rag`. Old results/freezes must remain separate. Run identity and final freeze include classifier file digests; prompt assets enter the code digest. Comparisons require matching classifier, router and IRCoT settings. Baselines and adaptive runs should be rerun together after classifier training to obtain matching metadata. Classifier initialization is excluded from per-question latency, while every route inference is counted.

This is an aligned local implementation, not a complete reproduction of the paper:

- Corpus and BM25 remain the project's shared reduced corpus and SQLite FTS5, rather than the official Elasticsearch/full Wikipedia indexes. Retrieval ranking, fuzzy duplicate filtering and long-paragraph rejection differ.
- Context is capped at 18,000 characters and model input at 6,000 tokens. Evidence beyond the character budget is excluded for both generator and verifier. If the remaining test example alone exceeds the token limit, inference fails visibly instead of silently dropping evidence.
- Sentence segmentation uses the upstream spaCy `en_core_web_sm` model; package/model versions may differ. Training truncates exceptionally long questions to 384 tokens rather than creating overlapping windows.
- Generation uses the current native Hugging Face backend and existing precision settings. Chat Completions uses its JSON adapter and is an additional approximation; use FLAN-T5 for the aligned setup.
- Unified QA metrics and TrustRAG's abstention/verification semantics remain project-specific. Binary data and a trained classifier are not bundled automatically. The separate classifier consumes additional model memory; full training and XL evaluation require an appropriate GPU environment.

Official prompt text and its Apache-2.0 license are under `trustrag/prompts/adaptive_rag/`; `provenance.json` lists source paths, prompt set, commit and example IDs. No upstream scripts are imported at runtime.
