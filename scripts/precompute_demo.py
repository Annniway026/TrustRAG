"""Precompute six-system comparisons for the web demo with the evaluated FLAN-T5-XL setup.

Run on a GPU runtime (Colab L4/A100) after the models and the Adaptive-RAG classifier exist:

    python -m scripts.precompute_demo

The output JSON is self-contained (page revisions, passages and full traces), so the web demo can
replay it on a laptop without a GPU. Finished questions are skipped on rerun; use --refresh to redo.
"""

import argparse
import json
import os
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from trustrag.compare import FixedRouter, compare, experiment_settings, load_backend
from trustrag.data import Retriever
from trustrag.models import ModelError
from trustrag.wiki import load_corpus, parse_page


def parser():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--cases", type=Path, default=Path("configs/demo-cases.json"))
    cli.add_argument("--output", type=Path, default=Path("runs/web-demo/examples.json"))
    cli.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    cli.add_argument("--page-cache", type=Path, default=Path("runs/web-demo/pages"))
    cli.add_argument("--backend", choices=("flan-t5", "chat-completions", "fixture"), default="flan-t5")
    cli.add_argument("--model", help="Defaults to the model in --config.")
    cli.add_argument("--model-version", help="Defaults to the revision in --config.")
    cli.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="auto")
    cli.add_argument("--minicheck", help="Defaults to the verifier in --config.")
    cli.add_argument("--classifier-checkpoint", type=Path, default=Path(".checkpoints/adaptive-classifier"))
    cli.add_argument("--cache-dir", type=Path, default=Path(".checkpoints"))
    cli.add_argument("--k", type=int, default=2, help="TrustRAG correction budget.")
    cli.add_argument("--threshold", type=float, default=0.5, help="MiniCheck support threshold.")
    cli.add_argument("--manual-route", choices=("direct", "single", "multi"),
                     help="Testing only: use a fixed route when no classifier checkpoint exists.")
    cli.add_argument("--refresh", action="store_true", help="Recompute questions already in --output.")
    return cli


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(staging, path)


def main():
    args = parser().parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    model_config = config.get("model", {})
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    linked_pages = cases.get("linked-pages", 10)
    base = experiment_settings(args.config, args.k, args.threshold)
    if args.backend != "fixture" and not args.classifier_checkpoint.is_dir() and not args.manual_route:
        print(f"No classifier at {args.classifier_checkpoint}: adaptive and trustrag would have no router. "
              "Train it first (see ADAPTIVE_RAG.md).", file=sys.stderr)
        return 2

    try:
        model, verifier, router, metadata = load_backend(
            args.backend, args.model or model_config.get("model"), args.base_url,
            max_tokens=model_config.get("max-tokens", 350),
            model_version=args.model_version or (model_config.get("model-version") if not args.model else None),
            max_input_tokens=model_config.get("max-input-tokens", 6000), device=args.device, dtype=args.dtype,
            minicheck=args.minicheck or model_config.get("minicheck", "roberta-large"), cache_dir=args.cache_dir,
            classifier=args.classifier_checkpoint)
    except ModelError as error:
        print(f"TrustRAG: {error}", file=sys.stderr)
        return 2
    if router is None and args.manual_route:
        router = FixedRouter(args.manual_route)
        metadata["classifier"] = router.metadata
    settings = {"k": args.k, "threshold": args.threshold, "top_k": base.top_k, "multi_top_k": base.multi_top_k,
                "max_hops": base.max_hops, "max_paragraphs": base.max_paragraphs,
                "context_chars": base.max_context_chars, "linked_pages": linked_pages}

    previous = json.loads(args.output.read_text(encoding="utf-8")) if args.output.is_file() else {}
    if previous and (previous.get("backend") != metadata or previous.get("settings") != settings):
        if not args.refresh:
            print(f"{args.output} was made with a different backend or settings; rerun with --refresh.", file=sys.stderr)
            return 2
        previous = {}
    done = {} if args.refresh else {(e["page_key"], e["question"]): e for e in previous.get("examples", [])}
    payload = {"schema_version": 1, "backend": metadata, "settings": settings,
               "pages": previous.get("pages", {}), "examples": []}

    for case in cases["cases"]:
        lang, _ = parse_page(case["page"])
        corpus, index = load_corpus(case["page"], args.page_cache, linked_pages)
        page_key = f"{lang}:{corpus['title']}"
        payload["pages"][page_key] = corpus
        if args.backend == "flan-t5":
            model.adaptive_dataset = case.get("prompts", "hotpotqa")
        with closing(Retriever(index)) as retriever:
            for item in case["questions"]:
                key = (page_key, item["question"])
                if key in done:
                    payload["examples"].append(done[key])
                    continue
                print(f"[{corpus['title']}] {item['question']}", file=sys.stderr)
                results = []
                for result in compare(item["question"], retriever, model, verifier, router, base):
                    answer = result["trace"]["answer"]
                    print(f"  {result['system']:>13}: {answer!r} ({result['error'] or result['trace']['reason']})",
                          file=sys.stderr)
                    results.append(result)
                payload["examples"].append({
                    "page_key": page_key, "question": item["question"], "answers": item.get("answers", []),
                    "prompts": case.get("prompts", "hotpotqa"), "results": results,
                    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                })
                save(args.output, payload)
    save(args.output, payload)
    print(f"Saved {len(payload['examples'])} examples to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
