"""Download a fixed MiniCheck revision and tokenizer resources locally."""

import argparse
import json
import os
from pathlib import Path


CHECKPOINTS = {
    "roberta-large": ("lytang/MiniCheck-RoBERTa-Large", "74c8919647e61ed0f71bc177d94f10930f090068", "minicheck-roberta-model.json"),
    "flan-t5-large": ("lytang/MiniCheck-Flan-T5-Large", "96eafd01cee2d16cf81aaa2fb226b14f422a37b3", "minicheck-model.json"),
}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--minicheck", choices=CHECKPOINTS, default="roberta-large")
    args = cli.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(".checkpoints/huggingface").resolve()))
    os.environ.setdefault("NLTK_DATA", str(Path("nltk_data").resolve()))
    import nltk
    from huggingface_hub import snapshot_download

    for resource in ("punkt", "punkt_tab"):
        if not nltk.download(resource, download_dir="nltk_data", quiet=True):
            raise RuntimeError(f"Failed to download {resource}")
    repo, revision, filename = CHECKPOINTS[args.minicheck]
    snapshot = snapshot_download(repo, revision=revision, cache_dir=".checkpoints",
                                 allow_patterns=["*.json", "*.txt", "*.model", "pytorch_model.bin"])
    # MiniCheck's upstream constructor has no revision parameter. Pin its private
    # project cache reference; use HF_HUB_OFFLINE=1 during frozen experiments.
    refs = Path(".checkpoints") / ("models--" + repo.replace("/", "--")) / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(revision, encoding="utf-8")
    metadata = {"repo": repo, "revision": revision, "snapshot": snapshot}
    (Path(".checkpoints") / filename).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
