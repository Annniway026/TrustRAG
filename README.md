# TrustRAG

Compares fixed retrieval, adaptive retrieval, and adaptive RAG with verification and correction in terms of answer quality, evidence support, and inference cost.

See [PIPELINE.md](PIPELINE.md) for the full experiment procedure and [configs/experiment.json](configs/experiment.json) for the shared configuration. Run all commands from the repository root; on Windows, replace `python` with `.venv/Scripts/python.exe`.

See [ADAPTIVE_RAG.md](ADAPTIVE_RAG.md) for the official-code alignment, classifier preparation/training commands, and remaining differences. Adaptive/TrustRAG runs require a separately fine-tuned T5 classifier.

## Quick start

Google Colab (Plan C): upload [TrustRAG_PlanC.ipynb](TrustRAG_PlanC.ipynb) and the bundle ZIP; see [COLAB.md](COLAB.md).

```bash
python -m scripts.prepare_experiment --download
python -m scripts.run_experiment --phase smoke
python -m scripts.run_experiment --phase smoke --execute
```

The defaults are FLAN-T5-XL and MiniCheck-RoBERTa-Large. Model installation, downloads, GPU runs, and Colab migration are covered in the full guide. The default data is a shared reduced corpus over six datasets; it is not an official full-corpus evaluation.

## Repository layout

| Path | Contents |
|---|---|
| `trustrag/` | Data loading, BM25, generator models, retrieval/verification/correction, experiment storage, and evaluation |
| `scripts/` | Data/model preparation, batch runs, scoring, analysis, and Colab bundling/backup |
| `configs/` | Six-dataset experiment config and an example full-corpus import config |
| `tests/` | Tests for data isolation, provenance checks, config freezing, model output, and metrics |
| `data/experiment/` | Question sets, shared corpora, indexes, and provenance manifest (ignored by Git) |
| `.checkpoints/` | Model cache (ignored by Git) |
| `runs/` | Run plans, SQLite results, logs, reports, and migration bundles (ignored by Git) |

## Offline verification

```bash
python -m unittest discover -s tests -v
python -m trustrag demo --output runs/demo.db
```

The demo uses a scripted model to exercise every system's execution path; it is not an experimental result. A real FLAN-T5-Small smoke run has checked the interfaces on all six datasets; the XL experiments and RAGAS judge scoring still need to be run separately.

See [CLAIM_CONVERSION.md](CLAIM_CONVERSION.md) for observed conversion errors, validation safeguards, and the isolated semantic-review command to run before changing claim prompts.
