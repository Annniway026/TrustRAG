# TrustRAG

**Evidence-aware retrieval and verification for reliable question answering**

Can a language model improve its reliability by checking the evidence for its own answers and retrieving additional support when necessary? TrustRAG investigates this question through a controlled comparison of six retrieval and verification strategies on six open-domain and multi-hop QA datasets.

This Columbia University graduate course research project implements a fine-tuned T5 routing classifier, claim-level MiniCheck verification, budgeted answer correction, and selective abstention. Experiments measure answer accuracy, coverage, model calls, and latency using FLAN-T5-XL, BM25 retrieval, and a RoBERTa-Large verifier.

**Research highlights**

- Adaptive routing reached exact match 0.393 versus 0.423 for multi-step retrieval at roughly half the latency (3.2× versus 6.9× a single-step baseline).
- Adding verification increased exact match on answered questions to 0.494 while reducing coverage to 54%; overall exact match fell to 0.267.
- The results identify verifier calibration and correction effectiveness as important research directions. The final evaluation used 300 questions across shared reduced corpora, with five empty model outputs excluded.

[Results and figures](#results) · [Reproduce the experiments](#getting-started) · [Evaluation metrics](#metrics-and-outputs) · [Interactive demo](#demo)

**Presentation slides:** [Google Slides](https://docs.google.com/presentation/d/1Mx-xo9Ug_uBarl42OJIpi5c1gYT5U5iHmVCYbiHehbM/edit?usp=sharing)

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

## Results

Final run: 50 questions per dataset (300 in total) on the reduced corpora, using [configs/experiment-reduced.json](configs/experiment-reduced.json). Settings: FLAN-T5-XL in bf16 on a Colab L4 GPU, correction budget K=1, MiniCheck threshold 0.5, fixed before final evaluation. Five questions where FLAN-T5 returned empty text are excluded. The tables and figures are produced by [TrustRAG_Analysis.ipynb](TrustRAG_Analysis.ipynb).

Pooled over all six datasets (abstentions score 0 in EM and F1):

| System | EM | F1 | Coverage | EM on answered | Model calls / question | Latency vs. single-step |
|---|---|---|---|---|---|---|
| `no-retrieval` | 0.147 | 0.208 | 100% | 0.147 | 1.00 | 0.03× |
| `single-step` | 0.398 | 0.523 | 100% | 0.398 | 1.00 | 1.00× |
| `multi-step` | **0.423** | **0.542** | 100% | 0.423 | 5.78 | 6.93× |
| `adaptive` | 0.393 | 0.517 | 100% | 0.393 | 3.88 | 3.23× |
| `verifier-only` | 0.268 | 0.350 | 53.2% | **0.503** | 4.64 | 1.46× |
| `trustrag` | 0.267 | 0.352 | 54.0% | 0.494 | 7.48 | 3.63× |

*Model calls* count generator, router, and MiniCheck calls.

![F1 against LLM calls per question and relative latency, pooled by hop type](docs/figures/f1_vs_cost.png)

Main findings:

- **Routing saves cost.** `adaptive` gets close to `multi-step` (EM 0.393 vs. 0.423) at about half the latency (3.2× vs. 6.9× single-step).
- **Verification trades coverage for precision.** `trustrag` answers 54% of questions (69% single-hop, 39% multi-hop). On the questions it answers, its EM is 0.494, compared with 0.393 for `adaptive`.
- **Overall EM drops.** Because abstentions score 0, `trustrag` − `adaptive` EM is −0.127, with a paired bootstrap 95% CI of [−0.167, −0.090]. Abstentions removed 100 wrong drafts but also 38 correct ones, and correction fixed only one wrong draft.
- **A larger correction budget helps a little.** In the ablation (30 questions per dataset), `trustrag` EM rises from 0.217 (K=0) to 0.244 (K=1) and 0.256 (K=2).
- **The verifier separates right from wrong drafts only weakly.** Raising the threshold improves EM on answered questions much less than it reduces coverage. Calibrating MiniCheck on human-labelled claims is the main next step.

Results come from a small sample on reduced corpora with BM25 retrieval only, so treat them as indicative, not as a reproduction of Adaptive-RAG's published numbers.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| CUDA out of memory, or `GPU has … GiB; choose an L4 or A100 runtime` on Colab | FLAN-T5-XL with 6,000-token prompts needs at least 20 GB of GPU memory, so a 15 GB T4 does not fit it. Use an L4 or A100 runtime (Runtime → Change runtime type). Keep `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` set, as the Colab notebook does, to avoid fragmentation errors. Do not switch to a smaller model: results would no longer be comparable. |
| `CUDA unavailable: choose a GPU runtime` | The Colab runtime is CPU-only. Change the runtime type to a GPU. |
| `IRCoT needs spaCy en_core_web_sm` | Run `python -m spacy download en_core_web_sm`. In the Colab uv environment, which has no pip, the notebook installs the matching wheel for you. |
| `Train or import the Adaptive-RAG classifier at .checkpoints/adaptive-classifier before this phase` | The `adaptive` and `trustrag` systems need the T5 router. Train or import it following [ADAPTIVE_RAG.md](ADAPTIVE_RAG.md). On Colab, step 5 trains it once and saves it to `MyDrive/TrustRAG/classifiers/`, where later runs and teammates reuse it. The `smoke` phase does not need it. |
| A run stopped part-way: crash, disconnected Colab runtime, or Ctrl+C | Re-run the exact same command. Each question's result is saved in SQLite, so finished questions are skipped and failed ones are retried. On Colab, results are backed up to `MyDrive/TrustRAG/runs/<experiment name>/` every 180 seconds: reconnect, keep the ZIP and `EXPERIMENT_NAME` unchanged, and choose "Run all". Run only one process per result database. |
| `ModelError: FLAN-T5 returned empty text` for a few questions | FLAN-T5 occasionally returns nothing, for example on very long prompts. The question is recorded as an error and excluded from metrics. Use `--continue-on-error` so that one question does not stop the dataset. Many such errors in one configuration point to a real problem: check `<phase>/<dataset>/run.log`. |
| `Existing freeze differs; choose a new output_root`, or `Final requires a matching --freeze snapshot` | The configuration, code, data, or classifier changed after `--freeze`. To start a new experiment, set a new `output_root` and freeze again, instead of editing the old freeze. |
| `The ZIP changed: reset the runtime` on Colab | You uploaded a new bundle while the old one was still unpacked. Choose Runtime → Disconnect and delete runtime, then run the notebook again. |

## Demo

**Demo:** [Google Drive](https://drive.google.com/file/d/1t8bnubfFvcojT0nUONr_ciTnl0Ww1WGr/view)

[WEB_DEMO.md](WEB_DEMO.md) describes a Gradio page that answers a question about one Wikipedia article with all six systems side by side. It replays examples precomputed with FLAN-T5-XL on a GPU, and can answer new questions live through a Chat Completions API.

## Preliminary study

The [`preliminary_study/`](preliminary_study/) folder holds a smaller, separate implementation used to study the correction budget K and the support threshold τ before building the final system. It uses different models and retrieval, so its scores are not comparable with the results above. See its [README](preliminary_study/README.md) for setup and run steps.

## Repository layout

| Path | Purpose |
|---|---|
| `trustrag/` | Data loading, retrieval, model adapters, routing, verification, correction, storage, and evaluation |
| `trustrag/prompts/adaptive_rag/` | Upstream prompt assets, provenance, and license |
| `scripts/` | Data/model preparation, classifier training, batch experiments, analysis, and Colab utilities |
| `configs/` | Experiment configurations and full-corpus import example |
| `tests/` | Offline tests and claim-conversion fixtures |
| `labels/` | Human claim annotations for verifier calibration |
| `docs/figures/` | Result figures used in this README |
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
