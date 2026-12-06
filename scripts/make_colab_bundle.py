"""Pack code, prepared data and classifier training data for the Plan C Colab notebook.

Model weights are not included; the notebook downloads them at pinned revisions.
Upload the ZIP together with TrustRAG_PlanC.ipynb (see COLAB.md).

    python -m scripts.make_colab_bundle
"""

import argparse
import json
import zipfile
from pathlib import Path

from scripts.preparation import sha256


CODE = ("trustrag", "scripts", "tests", "configs", "labels")
FILES = (
    "README.md", "PIPELINE.md", "CLAIM_CONVERSION.md", "ADAPTIVE_RAG.md", "COLAB.md",
    "requirements-model.txt", "requirements-model-lock.txt", "requirements-ragas.txt",
    "data/classifier/official-flan_t5_xl-binary_silver.json",
    "data/classifier/official-flan_t5_xl-binary_silver.manifest.json",
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("dist/TrustRAG_PlanC_bundle.zip"))
    args = cli.parse_args()
    if not Path("data/experiment/manifest.json").is_file():
        cli.error("Run python -m scripts.prepare_experiment first")
    paths = [Path(name) for name in FILES]
    # Upstream processed_data is only needed to re-prepare splits, which the notebook never does.
    paths += sorted(p for p in Path("data/experiment").rglob("*")
                    if p.is_file() and "processed_data" not in p.parts)
    for directory in CODE:
        paths += sorted(p for p in Path(directory).rglob("*")
                        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"Missing files: {missing}")
    # The digest file lets the notebook confirm the upload arrived intact.
    digests = {p.as_posix(): sha256(p) for p in paths}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in paths:
            bundle.write(path, path.as_posix())
        bundle.writestr("BUNDLE_SHA256.json", json.dumps(digests, indent=2))
    print(json.dumps({"output": str(args.output), "files": len(paths),
                      "megabytes": round(args.output.stat().st_size / 2**20, 1)}, indent=2))


if __name__ == "__main__":
    main()
