# TrustRAG

TrustRAG is a research framework for comparing fixed retrieval, adaptive retrieval, and adaptive retrieval with evidence verification and answer correction. It measures answer quality, evidence support, abstention, and inference cost across six question-answering datasets.

## How it works

The adaptive systems use a separately fine-tuned T5 classifier to choose between answering directly, retrieving once, and retrieving over multiple reasoning steps. TrustRAG converts the draft answer into factual claims and checks them against the retrieved evidence with MiniCheck. Unsupported main claims trigger additional retrieval and answer revision, up to a configured correction budget. If the answer cannot be verified, the system abstains.

| System | Retrieval | Verification and correction |
|---|---|---|
| `no-retrieval` | None | None |
| `single-step` | One BM25 search | None |
| `multi-step` | Iterative retrieval and sentence-level reasoning | None |
| `adaptive` | T5 classifier selects direct, single-step, or multi-step | None |
| `trustrag` | Same classifier and initial retrieval as `adaptive` | MiniCheck verification and budgeted correction |
| `verifier-only` | Fixed single-step retrieval | MiniCheck verification and budgeted correction |

The default experiment uses **FLAN-T5-XL**, **MiniCheck RoBERTa-Large**, and **SQLite FTS5 BM25**. A Chat Completions backend is also available. Adaptive and TrustRAG runs require a trained classifier checkpoint; the generator does not act as the router.

## Datasets and evaluation setting

Supported datasets are SQuAD, Natural Questions, TriviaQA, MuSiQue, HotpotQA, and 2WikiMultiHopQA.

The default setup builds shared reduced corpora from upstream dev/final candidate passages. SQuAD, Natural Questions, and TriviaQA share one index; each multi-hop dataset has its own index. Questions query these shared indexes rather than individual candidate sets.

This is a transductive reduced-corpus evaluation, not an official full-corpus reproduction of Adaptive-RAG. See [ADAPTIVE_RAG.md](ADAPTIVE_RAG.md) for implementation alignment, classifier training, and remaining differences. User-supplied full corpora can be configured using [configs/full-corpora.example.json](configs/full-corpora.example.json).

## Getting started

Run commands from the repository root. Python 3.11 is the tested version. Create and activate a virtual environment, install a PyTorch build appropriate for your hardware, then install the model dependencies:

```bash
python -m pip install -r requirements-model.txt
python -m spacy download en_core_web_sm
python -m scripts.prepare_experiment --download
python -m scripts.download_flan_t5 --model google/flan-t5-xl --revision 7d6315df2c2fb742f0f5b556879d730926ca9001
python -m scripts.download_verifier --minicheck roberta-large
```

On Windows, you can use `.venv/Scripts/python.exe` in place of `python`. Model downloads are stored in `.checkpoints/`; prepared data and indexes are stored in `data/experiment/`.

Inspect the execution plan and run a small single-step smoke test:

```bash
python -m scripts.run_experiment --phase smoke
python -m scripts.run_experiment --phase smoke --execute
```

Without `--execute`, the script audits the prepared inputs and writes a run plan without starting model inference. The smoke phase does not require the adaptive classifier.

For all six systems, first train or import a compatible classifier following [ADAPTIVE_RAG.md](ADAPTIVE_RAG.md), then run:

```bash
python -m scripts.run_experiment --phase pilot --execute
python -m scripts.analyze_experiment --phase pilot
python -m scripts.run_experiment --phase dev --execute
python -m scripts.analyze_experiment --phase dev
```

Select settings on pilot/dev, update the final configuration, and freeze it before final evaluation:

```bash
python -m scripts.run_experiment --phase final --freeze
python -m scripts.run_experiment --phase final --execute
python -m scripts.analyze_experiment --phase final
```

The shared configuration is [configs/experiment.json](configs/experiment.json). Results are saved per question in SQLite, allowing matching runs to resume. The final freeze records configuration, code, data, and classifier identities to detect changes.

See [PIPELINE.md](PIPELINE.md) for the full experiment procedure, model-server setup, calibration, and report commands. For Google Colab setup and result backups, see [COLAB.md](COLAB.md).

## Metrics and outputs

Reports include exact match, token F1, answer accuracy, coverage and abstention, retrieval and model-call counts, correction rounds, and latency. Paired comparisons track improvements and regressions relative to the adaptive baseline, with bootstrap intervals available through the analysis scripts.

RAGAS faithfulness scoring is optional and requires `requirements-ragas.txt` plus a separate judge service. Unscored faithfulness is left empty. See [PIPELINE.md](PIPELINE.md) for scoring commands and [CLAIM_CONVERSION.md](CLAIM_CONVERSION.md) for claim-conversion checks and human review.

## Repository layout

| Path | Purpose |
|---|---|
| `trustrag/` | Data loading, retrieval, model adapters, routing, verification, correction, storage, and evaluation |
| `trustrag/prompts/adaptive_rag/` | Upstream prompt assets, provenance, and license |
| `scripts/` | Data/model preparation, classifier training, batch experiments, analysis, and Colab utilities |
| `configs/` | Experiment configurations and full-corpus import example |
| `tests/` | Offline tests and claim-conversion fixtures |
| `labels/` | Human claim annotations for verifier calibration |
| `data/` | Prepared questions, corpora, indexes, and classifier training data; ignored by Git |
| `.checkpoints/` | Downloaded models and trained classifier; ignored by Git |
| `runs/` | Run plans, result databases, logs, and analysis reports; ignored by Git |
| `dist/` | Generated distribution bundles; ignored by Git |

## Offline checks

```bash
python -m unittest discover -s tests -v
python -m trustrag demo --output runs/demo.db
```

The demo uses deterministic scripted models to exercise the execution paths without downloading weights or calling model services. It validates the workflow; it does not produce model-quality evidence. Full model experiments and judge scoring must be run separately.
