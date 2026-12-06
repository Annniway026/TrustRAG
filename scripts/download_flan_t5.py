"""Download and pin FLAN-T5 weights before an offline pilot run."""

import argparse
import json
import os
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", default="google/flan-t5-xl",
                     choices=["google/flan-t5-" + size for size in ("small", "base", "large", "xl", "xxl")])
    cli.add_argument("--revision")
    args = cli.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(".checkpoints/huggingface").resolve()))
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(args.model, revision=args.revision)
    if not any(file.rfilename.endswith(".safetensors") for file in info.siblings):
        raise ValueError("Selected revision has no safetensors weights")
    print(f"Downloading {args.model} revision {info.sha}", flush=True)
    snapshot = snapshot_download(args.model, revision=info.sha, cache_dir=".checkpoints",
                                 allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"])
    refs = Path(".checkpoints") / ("models--" + args.model.replace("/", "--")) / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(info.sha, encoding="utf-8")
    metadata = {"repo": args.model, "revision": info.sha, "snapshot": snapshot}
    path = Path(".checkpoints") / (args.model.split("/")[-1] + ".json")
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
