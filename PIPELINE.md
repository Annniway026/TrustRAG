# Six-Dataset Experiment Pipeline

Default configuration: [configs/experiment.json](configs/experiment.json). Run the commands below from the project root; on Windows replace `python` with `.venv/Scripts/python.exe`, on Linux/Colab use the environment's `python`.

## Adaptive-RAG implementation

The default adaptive backbone now uses a separately trained T5 A/B/C classifier and sentence-level IRCoT. Read [ADAPTIVE_RAG.md](ADAPTIVE_RAG.md) and complete the `router-train` / classifier training stage before running any phase containing adaptive or TrustRAG. The new output roots end in `-adaptive-rag`; keep older prompt-router results separate.

## Prepared data

The current setup uses a **shared reduced corpus** in `data/experiment/`. Questions come from the Adaptive-RAG processed archive at a pinned commit, and the download script verifies a fixed SHA256. Each dataset has dev=500, final=500, pilot=30 (seed=42). Pilot is a subset of dev; dev and final are checked to be disjoint by ID and by normalized question text.

| Dataset | Shared index | Deduplicated passages |
|---|---|---:|
| SQuAD, NQ, TriviaQA | wiki.db | 46,630 |
| HotpotQA | hotpotqa.db | 9,823 |
| MuSiQue | musique.db | 11,475 |
| 2WikiMultiHopQA | 2wikimultihopqa.db | 6,299 |

Each corpus is a shared pool of **all candidate passages** from the corresponding datasets' dev/final questions; the three single-hop datasets share one pool. Construction reads only title/text, never supporting labels, answers, or reasoning steps, and no question gets a dedicated candidate set. This is a transductive reduced-corpus setting that includes the evaluation questions' candidate passages; it must not be called official fullwiki or compared directly with full-corpus results from the paper.

`manifest.json` records corpus/question SHA256s, index IDs, sizes, splits, and a pilot retrieval non-empty check. The non-empty check only validates the interface; it does not measure supporting-evidence recall. The earlier HotpotQA validation pool and integration pilot are kept and are not mixed into the new experiment directory.

## 1. Environment and preparation

The project already has a `.venv`. On a new GPU environment, first install the PyTorch build that matches the hardware, then install the dependencies:

```bash
python -m pip install -r requirements-model.txt
python -m nltk.downloader -d nltk_data punkt punkt_tab
python -m spacy download en_core_web_sm
python -m scripts.prepare_experiment --download
python -m scripts.download_flan_t5 --model google/flan-t5-xl
python -m scripts.download_verifier --minicheck roberta-large
python -m scripts.verifier_smoke --minicheck roberta-large
```

If the data is already present, run `python -m scripts.prepare_experiment` directly. Re-running preparation verifies provenance and reuses the indexes; if the sources changed, reuse is refused and you must pass a new `--output`. After moving to a new machine, re-preparing the indexes is recommended; paths in the run config are relative to the project root. `data/`, models, and `runs/` are ignored by Git; copy or rebuild them separately when migrating.

The default generator is `google/flan-t5-xl` and the default verifier is MiniCheck RoBERTa-Large. Before running on a GPU, check that there is enough memory to load both at once; for local CPU checks you can use Small. Small is only a wiring check and cannot replace the XL results. To use a model server instead, set the config's `model` to:

```json
{"backend":"chat-completions", "model":"YOUR_MODEL", "model-version":"YOUR_CHECKPOINT", "base-url":"http://127.0.0.1:8000/v1", "minicheck":"roberta-large"}
```

The API key is read only from the `TRUSTRAG_API_KEY` environment variable. The model server must support the existing JSON prompt protocol. After downloading, you can set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` to run offline. Pinned dependencies are in `requirements-model-lock.txt`.

## 2. Check the run plan and smoke test

```bash
python -m scripts.run_experiment --phase smoke
python -m scripts.run_experiment --phase smoke --execute
```

Without `--execute`, the script audits the data and writes the full commands to `runs/experiment/smoke-plan.json`. By default, smoke runs 3 questions per dataset with single-step only, 18 executions in total. You can also prepare and execute in one step:

```bash
python -m scripts.run_experiment --prepare --phase smoke --execute
```

Low-resource local interface check:

```bash
python -m scripts.run_experiment --phase smoke --model google/flan-t5-small --device cpu --sample 1 --execute
```

Datasets run sequentially to avoid loading models concurrently; the model is currently reloaded for each dataset. Changing the model or phase config produces a different run ID, so a database may hold several configurations, which the summaries tell apart by run ID. Using a separate `output_root` for each model/verifier is recommended.

## 3. Pilot, calibration, and dev

```bash
python -m scripts.run_experiment --phase pilot --execute
python -m scripts.analyze_experiment --phase pilot
```

Pilot uses 30 questions per dataset and runs no-retrieval, single-step, multi-step, adaptive, TrustRAG, and verifier-only. The last two systems sweep K=0/1/2 and thresholds 0.4/0.5/0.6, for 22 configurations per dataset and 3,960 question executions across the six datasets. Adaptive is the classifier-routed baseline without verification; verifier-only is fixed single-step retrieval plus verification and correction.

Human calibration: copy `runs/experiment/pilot/analysis/claims-template.csv` to a different file and fill in `human_supported` (0/1 or true/false). Keep the labels in a separate file, because re-exporting overwrites the template.

```bash
python -m scripts.analyze_experiment --phase pilot --labels runs/labels-pilot.csv
python -m scripts.run_experiment --phase dev --execute
python -m scripts.analyze_experiment --phase dev
```

Calibration reports precision/recall/agreement; unlabeled rows are excluded. By default dev runs 500 questions per dataset x 22 configurations, 66,000 executions in total; use `--datasets nq hotpotqa` or `--sample 100` to narrow it. Tune only on dev/pilot; never choose parameters based on final.

## 4. Freeze and final

Based on the dev results, set the config's `phases.final.threshold` to a single threshold (the default 0.5 is only a starting point). By default final keeps K=0/1/2 as a budget ablation; you can also switch to a fixed budget beforehand. Once the model revision, retrieval config, and evaluation sample size are fixed:

```bash
python -m scripts.run_experiment --phase final --freeze
python -m scripts.run_experiment --phase final --execute
python -m scripts.analyze_experiment --phase final
```

By default this is 500 questions x 10 configurations per dataset, 30,000 executions across the six datasets. `frozen.json` pins the config, a digest of the core code, and the data manifest; if any of them change, final refuses to run, so use a new output directory for a new experiment. `--freeze` records that the experimenter has finished the dev selection; the script does not pick the threshold for you. Results are committed to SQLite per question; re-running the exact same command resumes and retries errors. Run only one process per database at a time.

## Reduced six-dataset experiment

[configs/experiment-reduced.json](configs/experiment-reduced.json) runs 50 final questions per dataset (6 systems, K=1, threshold 0.5 fixed before seeing any final result; no dev tuning) and an `ablation` phase on 30 of those same questions (TrustRAG and verifier-only at K=0 and K=2; K=1 comes from final). The ablation phase shares the final freeze. Three sessions can each run one single-hop and one multi-hop dataset with `--datasets`, using the same config and code:

```bash
python -m scripts.run_experiment --config configs/experiment-reduced.json --phase final --freeze --datasets squad hotpotqa
python -m scripts.run_experiment --config configs/experiment-reduced.json --phase final --execute --datasets squad hotpotqa
python -m scripts.run_experiment --config configs/experiment-reduced.json --phase ablation --execute --datasets squad hotpotqa
```

After copying every session's `final/<dataset>/` and `ablation/<dataset>/` into one root, pool by question type:

```bash
python -m scripts.pooled_analysis --root runs/experiment-reduced-adaptive-rag
```

`pooled/` holds single-hop / multi-hop / all tables, paired bootstrap intervals for the system contrasts, the K curve, a risk-coverage sweep (the K=0 rule re-applied offline to the round-0 verifier scores recorded in final), and a check that this derived K=0 rule matches the real K=0 runs. Per-dataset results at n=50 have wide intervals; draw conclusions from the pooled categories. The Colab notebook implements this plan and requires the same trained classifier checkpoint in every session.

## 5. RAGAS and reports

This requires a separate Chat Completions judge service and the optional dependencies; judge cost is not counted as online inference.

```bash
python -m pip install -r requirements-ragas.txt
python -m scripts.score_experiment --phase final --base-url http://127.0.0.1:8000/v1 --model YOUR_JUDGE --model-version YOUR_JUDGE_REVISION --execute
python -m scripts.analyze_experiment --phase final --judge-id JUDGE_ID
```

Authentication uses `TRUSTRAG_JUDGE_API_KEY`. Each dataset's `judge-result.json` records the judge ID; all datasets must use the same service, checkpoint, and version. Re-running the same scoring command resumes. Without scoring, faithfulness stays empty and must not be read as zero.

Each dataset produces `results.db`, `command.json`, `run.log`, and `analysis/`; the latter contains prediction JSONL, metric CSV/JSON, TrustRAG/adaptive paired results, and claim/evidence annotation sheets. The global `<phase>/analysis/` contains:

- `summary.csv`, `report.json`, `tables.md`: dataset x system x K/threshold, with quality, abstention, call-count, and latency metrics.
- `paired-bootstrap.csv`: EM/F1 differences of TrustRAG versus adaptive under the same configuration, with 95% paired bootstrap intervals (2,000 iterations by default, seed=42); only successfully paired questions are included, and no multiple-comparison correction is applied.
- `claims-template.csv`, `calibration.csv`: human annotation template and calibration statistics.

Evaluation uses the project's unified EM/F1/Acc rules, not each dataset's official scorer. The classifier and IRCoT implementation are aligned with the official code; remaining retrieval, training and segmentation differences are documented in [ADAPTIVE_RAG.md](ADAPTIVE_RAG.md).

## Full-corpus entry point (future work)

Prepare the raw DPR Wikipedia, HotpotQA abstracts, 2Wiki, and MuSiQue corpora from the sources listed in the [Adaptive-RAG repository](https://github.com/starsuzi/Adaptive-RAG#datasets), edit [configs/full-corpora.example.json](configs/full-corpora.example.json), then run:

```bash
python -m scripts.prepare_experiment --output data/experiment-full --full-corpora configs/full-corpora.example.json
```

This entry point imports and validates corpora you provide; it does not download the very large corpora automatically or guarantee their completeness. Check passage counts and versions against the official releases, then point the experiment config's `data_root` and `output_root` at separate directories.

## Migrating to Colab / GPU

```bash
python -m scripts.make_colab_bundle  # writes dist/TrustRAG_Colab_bundle.zip
```

The bundle contains the code, configs, the six datasets' question sets, the four indexes, corpora, and checksums, but no model weights. Upload it and extract it to Colab's local disk, install dependencies and download models as described above; with the indexes in place you can run `scripts.run_experiment` directly. Keep the SQLite results on local disk and back them up to Drive with the mirror script:

```bash
python -m scripts.colab_run --local runs/experiment --mirror /content/drive/MyDrive/TrustRAG/runs/experiment -- python -m scripts.run_experiment --phase pilot --execute
```

After migrating, first check the digests in `BUNDLE_SHA256.json` to make sure the upload is complete. Manifests inside the bundle use cross-platform relative paths. In Colab, mount Google Drive, extract the bundle into a local working directory, then follow the environment, model download, and run commands in this guide.

## Local verification

```bash
python -m unittest discover -s tests -v
python -m trustrag demo --output runs/pipeline-check/smoke/fixture/results.db
python -m scripts.analyze_experiment --root runs/pipeline-check --phase smoke
```

The offline fixture exercises every system, correction/abstention, storage, and summaries; the real Small smoke run only checks the single-step QA interface. The XL multi-system experiments and RAGAS judge scoring must be run separately; wiring tests must not be reported as experimental results.
