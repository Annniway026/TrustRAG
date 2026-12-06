"""Check the real MiniCheck model on supported and contradictory claims."""

import argparse
import json
import os
import time
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--minicheck", choices=("flan-t5-large", "roberta-large"), default="roberta-large")
    args = cli.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(".checkpoints/huggingface").resolve()))
    os.environ.setdefault("NLTK_DATA", str(Path("nltk_data").resolve()))
    import torch
    from trustrag.models import MiniCheckVerifier

    torch.set_num_threads(2)
    started = time.perf_counter()
    verifier = MiniCheckVerifier(args.minicheck, Path(".checkpoints"))
    claims = ["Paris is the capital of France.", "Berlin is the capital of France."]
    evidence = ["Paris is the capital and largest city of France. Berlin is the capital of Germany."]
    scores = verifier.scores(claims, evidence)
    passed = scores[0] >= 0.5 and scores[1] < 0.5
    metadata = Path(".checkpoints/minicheck-roberta-model.json" if args.minicheck == "roberta-large"
                    else ".checkpoints/minicheck-model.json")
    result = {"passed": passed, "claims": claims, "evidence": evidence, "scores": scores,
              "elapsed_seconds": time.perf_counter() - started, "torch": torch.__version__,
              "cuda": torch.cuda.is_available(), "minicheck": args.minicheck,
              "model": json.loads(metadata.read_text()) if metadata.exists() else None}
    Path("runs").mkdir(exist_ok=True)
    Path("runs/minicheck-smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
