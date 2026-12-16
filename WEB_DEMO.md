# Web demo

`scripts/web_demo.py` is a Gradio page that compares the six systems on one Wikipedia article. Enter a page and a question, and it shows each system's answer, route, outcome and cost, plus expandable traces: searches, multi-step reasoning, the evidence passages and the MiniCheck score of every claim in each verification round.

The page fetches the article (and, optionally, the first pages it links to that its text mentions), splits it into ~100-word passages, and builds the same SQLite FTS5 BM25 index the experiments use. Retrieval settings come from `configs/experiment.json`. Steps that several systems share run once per question and are reused, so for example verifier-only always starts from the single-step draft.

The demo illustrates single questions. It is not an evaluation: one article is a much smaller corpus than the experiment indexes.

It has two modes:

| Tab | Generator | Needs |
|---|---|---|
| Precomputed examples | FLAN-T5-XL with the trained classifier, exactly as evaluated | Nothing at view time; examples are made once on a GPU |
| Live | Any OpenAI-compatible Chat Completions model | An API endpoint; MiniCheck runs locally (about 3 GB free RAM on CPU) |

Install the UI on top of the model requirements:

```bash
python -m pip install -r requirements-demo.txt
```

Gradio is kept below 6 because Gradio 6 requires `huggingface-hub>=1.16`, which the pinned `transformers==4.45.2` does not accept.

## 1. Precompute examples on a GPU (Colab L4/A100)

Use the standalone demo notebook; it does not need the experiment notebook to be open:

1. Run `python -m scripts.make_demo_colab` to write `TrustRAG_Demo_Colab.ipynb` and `dist/TrustRAG_Demo_bundle.zip`.
2. Upload the ZIP to the root of Google Drive, open the notebook in Colab on an L4 or A100 runtime and choose "Run all".

The notebook builds the pinned environment, downloads FLAN-T5-XL and MiniCheck, reuses the classifier the experiment saved to `MyDrive/TrustRAG/classifiers/` (training it if missing), then runs `python -m scripts.precompute_demo` and saves `MyDrive/TrustRAG/web-demo/examples.json`. Its last cell starts the web page with a public `gradio.live` link, so the live tab can also use FLAN-T5-XL while the runtime is up.

`precompute_demo` runs every question in [configs/demo-cases.json](configs/demo-cases.json) through all six systems with the model and verifier from `configs/experiment.json` (K=2, threshold 0.5 by default). The output is self-contained: it stores the page revisions, the passages and full traces. Finished questions are skipped on rerun; use `--refresh` to recompute after changing settings. Copy the JSON from Drive to `runs/web-demo/examples.json` on the presenting machine.

Each case picks the Adaptive-RAG few-shot prompt set with `"prompts"` (default `hotpotqa`). `answers` is optional; an empty list marks a question the page cannot answer, where abstaining is the desired behaviour.

## 2. Show the examples (no model needed)

```bash
python -m scripts.web_demo --examples-only
```

Open http://127.0.0.1:7860.

## 3. Live questions with an API model

```bash
export TRUSTRAG_API_KEY=...        # PowerShell: $env:TRUSTRAG_API_KEY = "..."
python -m scripts.web_demo --base-url https://<provider>/v1 --model <model-name>
```

Both tabs are shown. Without a classifier checkpoint, a dropdown chooses the route that Adaptive-RAG and TrustRAG use, and the page says so. The live tab can also run FLAN-T5 directly on a GPU runtime (`--backend flan-t5 --model google/flan-t5-xl`); on Colab add `--share` for a public link.

`--backend fixture` runs the scripted offline fixture from `trustrag/demo.py` and is useful for checking the UI without models.
