"""Web demo: ask a question about a Wikipedia page and compare the six systems side by side.

Two tabs:
  * Precomputed examples: replays runs/web-demo/examples.json made on a GPU with FLAN-T5-XL
    (scripts/precompute_demo.py). Needs no model at all.
  * Live: fetches the page, builds a BM25 index and runs the six systems now. By default the
    generator is any OpenAI-compatible Chat Completions API, while MiniCheck (and the classifier, if
    present) run locally on CPU.

    python -m scripts.web_demo --examples-only
    TRUSTRAG_API_KEY=... python -m scripts.web_demo --base-url https://api.example.com/v1 --model <name>
"""

import argparse
import json
import sys
import threading
from contextlib import closing
from pathlib import Path

from trustrag.compare import ROUTES, FixedRouter, compare, experiment_settings, load_backend
from trustrag.data import Retriever
from trustrag.demo_view import details, page_info, summary
from trustrag.models import ModelError
from trustrag.pipeline import SYSTEMS
from trustrag.wiki import WikiError, load_corpus, write_index

CSS = ".gradio-container{max-width:1280px !important}"
LIVE_EXAMPLES = [
    ["Apollo 11", "Who was the command module pilot of Apollo 11?"],
    ["Apollo 11", "In which city was the command module pilot of Apollo 11 born?"],
    ["Marie Curie", "Which element did Marie Curie name after her native country?"],
    ["Marie Curie", "What was Marie Curie's favourite flower?"],
]


def parser():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--examples", type=Path, default=Path("runs/web-demo/examples.json"))
    cli.add_argument("--examples-only", action="store_true", help="Do not load any model; hide the live tab.")
    cli.add_argument("--backend", choices=("chat-completions", "flan-t5", "fixture"), default="chat-completions")
    cli.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    cli.add_argument("--model", help="Chat model name, or the FLAN-T5 model id for --backend flan-t5.")
    cli.add_argument("--model-version")
    cli.add_argument("--prompts", default="hotpotqa", help="FLAN-T5 few-shot prompt set (dataset name).")
    cli.add_argument("--timeout", type=float, default=120)
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--minicheck", default="roberta-large")
    cli.add_argument("--classifier-checkpoint", type=Path, default=Path(".checkpoints/adaptive-classifier"))
    cli.add_argument("--cache-dir", type=Path, default=Path(".checkpoints"))
    cli.add_argument("--page-cache", type=Path, default=Path("runs/web-demo/pages"))
    cli.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    cli.add_argument("--host", default="127.0.0.1")
    cli.add_argument("--port", type=int, default=7860)
    cli.add_argument("--share", action="store_true", help="Create a public gradio.live link (for Colab).")
    return cli


def load_examples(path):
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"{path} has an unsupported schema version.")
    return data


def example_label(data, number):
    example = data["examples"][number]
    return f"{data['pages'][example['page_key']]['title']} — {example['question']}"


def backend_note(metadata, settings=None):
    if not metadata:
        return ""
    parts = [f"Generator: {metadata.get('model')} ({metadata.get('backend')}"
             + (f", {metadata['dtype']} on {metadata['device']}" if metadata.get("dtype") else "") + ")"]
    if metadata.get("minicheck"):
        parts.append(f"verifier: MiniCheck {metadata['minicheck']}")
    classifier = metadata.get("classifier")
    if classifier and classifier.get("checkpoint_sha256"):
        parts.append(f"router: fine-tuned T5 classifier ({classifier['checkpoint_sha256'][:10]})")
    elif classifier:
        parts.append(f"router: {classifier.get('protocol')}")
    if settings:
        parts.append(f"K={settings['k']}, threshold={settings['threshold']}")
    return '<div class="tr-note">' + " · ".join(parts) + "</div>"


def reference_note(answers):
    if answers:
        return f"**Reference answer:** {' / '.join(answers)}"
    return "**Reference answer:** none — the page does not say, so the desired behaviour is to abstain."


def fixture_corpus(cache_dir):
    from trustrag.demo import PASSAGES
    corpus = {"lang": "en", "title": "Offline fixture", "url": "", "revid": None, "linked_pages": [],
              "passages": [dict(p, section="") for p in PASSAGES]}
    directory = Path(cache_dir) / "fixture"
    index = directory / "index.db"
    return corpus, (index if index.is_file() else write_index(corpus, directory))


def build_app(args, examples, live):
    import gradio as gr

    with gr.Blocks(title="TrustRAG demo", css=CSS) as app:
        gr.Markdown("# TrustRAG: six retrieval strategies on one Wikipedia page\n"
                    "Ask a question about a page and compare no retrieval, single-step, multi-step, "
                    "Adaptive-RAG, TrustRAG and verifier-only answers, with the evidence and claim checks behind each.")
        with gr.Tab("Precomputed examples (FLAN-T5-XL)"):
            if not examples or not examples["examples"]:
                gr.Markdown(f"No precomputed examples at `{args.examples}`. Generate them on a GPU runtime with "
                            "`python -m scripts.precompute_demo` and copy the JSON here.")
            else:
                choices = [(example_label(examples, i), i) for i in range(len(examples["examples"]))]
                picker = gr.Dropdown(choices=choices, value=0, label="Example")
                gr.HTML(backend_note(examples["backend"], examples["settings"]))
                ex_page, ex_ref = gr.HTML(), gr.Markdown()
                ex_summary, ex_details = gr.HTML(), gr.HTML()

                def show(number):
                    example = examples["examples"][number]
                    corpus = examples["pages"][example["page_key"]]
                    passages = {p["id"]: p for p in corpus["passages"]}
                    return (page_info(corpus), reference_note(example["answers"]),
                            summary(example["results"], example["answers"]), details(example["results"], passages))

                outputs = [ex_page, ex_ref, ex_summary, ex_details]
                picker.change(show, picker, outputs)
                app.load(show, picker, outputs)

        if live is not None:
            model, verifier, router, metadata = live
            lock = threading.Lock()
            with gr.Tab("Live"):
                gr.HTML(backend_note(metadata))
                with gr.Row():
                    page = gr.Textbox(label="Wikipedia page (title or URL)", value="Apollo 11", scale=2,
                                      interactive=args.backend != "fixture")
                    linked = gr.Slider(0, 20, value=10, step=1, label="Linked pages added to the corpus", scale=1)
                question = gr.Textbox(label="Question", placeholder="Ask something the page (or its linked pages) answers")
                with gr.Row():
                    k = gr.Slider(0, 3, value=2, step=1, label="Correction budget K (TrustRAG / verifier-only)")
                    threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="MiniCheck support threshold")
                    if router is None:
                        route = gr.Dropdown(list(ROUTES), value="single", label="Route for Adaptive-RAG / TrustRAG "
                                            "(no classifier checkpoint loaded, so pick it by hand)")
                    else:
                        route = gr.Dropdown(["classifier"], value="classifier", label="Route", interactive=False)
                answers = gr.Textbox(label="Reference answer (optional, ' | ' separates aliases)")
                button = gr.Button("Compare the six systems", variant="primary")
                status, live_page = gr.Markdown(), gr.HTML()
                live_summary, live_details = gr.HTML(), gr.HTML()
                if args.backend == "fixture":
                    from trustrag.demo import QUESTIONS
                    gr.Examples([["Offline fixture", q["question"]] for q in QUESTIONS], [page, question])
                else:
                    gr.Examples(LIVE_EXAMPLES, [page, question])

                def run_live(page_name, text, linked_pages, budget, cutoff, chosen_route, reference):
                    text = (text or "").strip()
                    if not text:
                        raise gr.Error("Enter a question.")
                    references = [a.strip() for a in (reference or "").split("|") if a.strip()]
                    yield "Fetching and indexing the page…", "", "", ""
                    try:
                        if args.backend == "fixture":
                            corpus, index = fixture_corpus(args.page_cache)
                        else:
                            corpus, index = load_corpus(page_name, args.page_cache, int(linked_pages))
                    except (WikiError, ValueError, OSError) as error:
                        raise gr.Error(str(error)) from error
                    passages = {p["id"]: p for p in corpus["passages"]}
                    active_router = router if router is not None else FixedRouter(chosen_route)
                    base = experiment_settings(args.config, int(budget), float(cutoff))
                    results = []
                    yield ("Running…", page_info(corpus), summary(results, references, SYSTEMS), "")
                    with lock, closing(Retriever(index)) as retriever:
                        for result in compare(text, retriever, model, verifier, active_router, base):
                            results.append(result)
                            remaining = SYSTEMS[len(results):]
                            yield ("Running…" if remaining else "Done.", page_info(corpus),
                                   summary(results, references, remaining), details(results, passages))

                button.click(run_live, [page, question, linked, k, threshold, route, answers],
                             [status, live_page, live_summary, live_details])
                question.submit(run_live, [page, question, linked, k, threshold, route, answers],
                                [status, live_page, live_summary, live_details])
    return app


def main():
    args = parser().parse_args()
    examples = load_examples(args.examples)
    live = None
    if not args.examples_only:
        if args.backend != "fixture" and not args.model:
            print("Pass --model for the live tab, or --examples-only to replay precomputed results.", file=sys.stderr)
            return 2
        print("Loading models for the live tab…", file=sys.stderr)
        try:
            live = load_backend(args.backend, args.model, args.base_url, args.timeout,
                                model_version=args.model_version, device=args.device, prompts=args.prompts,
                                minicheck=args.minicheck, cache_dir=args.cache_dir,
                                classifier=args.classifier_checkpoint)
        except ModelError as error:
            print(f"TrustRAG: {error}", file=sys.stderr)
            return 2
        if live[2] is None:
            print(f"No classifier at {args.classifier_checkpoint}; Adaptive-RAG/TrustRAG routes are chosen by hand.",
                  file=sys.stderr)
    elif examples is None:
        print(f"No examples at {args.examples}; generate them with python -m scripts.precompute_demo.", file=sys.stderr)
        return 2
    app = build_app(args, examples, live)
    app.queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
