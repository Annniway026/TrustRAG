"""Replay claim conversion cases for semantic review, without retrieval or verifier scoring."""

import argparse
import json
from pathlib import Path

from trustrag.flan_t5 import FlanT5Model, parse_claims
from trustrag.models import ModelError


# The validated-v2 prompt, kept to compare the tagged few-shot prompt against it.
PREVIOUS_INSTRUCTION = (
    "Rewrite the answer as self-contained factual sentences. Use the question to resolve references. "
    "Include every fact in the answer. Output one sentence per line, without explanations."
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", default="google/flan-t5-xl")
    cli.add_argument("--revision", required=True)
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    cli.add_argument("--dtype", default="auto", choices=("auto", "float32", "bfloat16"))
    cli.add_argument("--cases", type=Path, default=Path("tests/fixtures/claim_conversion.json"))
    cli.add_argument("--output", type=Path, default=Path("runs/claim-conversion-review.json"))
    cli.add_argument("--compare-previous", action="store_true",
                     help="Also run the untagged validated-v2 prompt.")
    args = cli.parse_args()
    import torch

    torch.set_num_threads(2)
    model = FlanT5Model(args.model, args.revision, Path(".checkpoints"), 350, 2048,
                        device=args.device, dtype=args.dtype)
    generate, raw = model.generate, {}

    def capture(*args, **kwargs):
        # Keep the raw decoder text so tag compliance can be reviewed alongside parsed claims.
        raw["text"] = None
        raw["text"] = generate(*args, **kwargs)
        return raw["text"]

    model.generate = capture
    results = []
    for case in json.loads(args.cases.read_text(encoding="utf-8")):
        result = dict(case)
        conversions = {"current": lambda: model.claims(case["question"], case["answer"])}
        if args.compare_previous:
            conversions["previous"] = lambda: parse_claims(model.generate(
                PREVIOUS_INSTRUCTION, [("Question", case["question"]), ("Answer", case["answer"])],
                "Statements", 160, require_complete=True))
        for name, convert in conversions.items():
            try:
                result[name] = {"claims": convert()}
            except ModelError as error:
                result[name] = {"error": str(error)}
            result[name]["raw"] = raw.get("text")
        results.append(result)
        print(json.dumps(result, ensure_ascii=True), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "model": args.model, **model.metadata,
        "review_required": True,
        "previous_instruction": PREVIOUS_INSTRUCTION if args.compare_previous else None,
        "note": "Successful parsing does not establish semantic correctness. Review each case against its rubric.",
        "results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
