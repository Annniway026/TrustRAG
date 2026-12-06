"""Audit, plan and run a resumable six-dataset experiment matrix."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from scripts.export_analysis import export
from scripts.prepare_experiment import audit_splits
from scripts.preparation import sha256
from trustrag.__main__ import parser as run_parser, settings_grid, validate_run
from trustrag.data import DATASETS, Retriever
from trustrag.experiment import source_version

PHASES = ("smoke", "router-train", "pilot", "dev", "final", "ablation")
# Phases that must run under the frozen final settings. The ablation phase (for example a K sweep on a
# subset of the final questions) shares the freeze but has its own question selection.
FROZEN_PHASES = ("final", "ablation")


def matches_freeze(saved, frozen, phase):
    keys = frozen.keys() if phase == "final" else frozen.keys() - {"selection"}
    return all(saved.get(key) == frozen[key] for key in keys)


def build_plan(config, phase, datasets=None, sample=None):
    root = Path(config["data_root"])
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    selected = datasets or config["datasets"]
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(DATASETS):
        raise ValueError("Provide unique, supported datasets")
    options = config["phases"][phase]
    if phase in FROZEN_PHASES and len(options["threshold"]) != 1:
        raise ValueError("Freeze one threshold on dev before final evaluation")
    plan = []
    for dataset in selected:
        info = manifest["datasets"][dataset]
        audited = audit_splits(root, dataset)
        if audited != info["splits"]:
            raise ValueError(f"{dataset}: question files changed since preparation")
        index = info["index"]
        for source, expected in index["provenance"]["sources"].items():
            if sha256(Path(source)) != expected:
                raise ValueError(f"Corpus changed: {source}")
        with closing(Retriever(Path(index["path"]))) as retriever:
            if (retriever.id, retriever.passage_count) != (index["id"], index["passages"]):
                raise ValueError(f"{dataset}: index identity changed")
        split = options["split"]
        count = sample if sample is not None else options.get("sample", audited[split]["count"])
        if count <= 0 or count > audited[split]["count"]:
            raise ValueError(f"{dataset}: sample must be 1..{audited[split]['count']}")
        output = Path(config["output_root"]) / phase / dataset
        db = output / "results.db"
        command = [sys.executable, "-m", "trustrag", "run", "--dataset", dataset,
                   "--split", f"{split}-{manifest['mode']}", "--questions", audited[split]["path"],
                   "--index", index["path"], "--output", str(db), "--seed", str(config["seed"]),
                   "--sample", str(count), "--retry-errors"]
        for key, value in (config["model"] | config["retrieval"] | config.get("adaptive", {})).items():
            if value is not None:
                command += ["--" + key, str(value)]
        for key in ("systems", "k", "threshold"):
            command += ["--" + key, *map(str, options[key])]
        # Validate exact underlying CLI before launching any model.
        args = run_parser().parse_args(command[3:])
        validate_run(args)
        configurations = len(list(settings_grid(args.systems, args.k, args.threshold,
                                               args.top_k, args.max_hops, args.context_chars)))
        plan.append({"dataset": dataset, "setting": manifest["setting"], "questions": count,
                     "configurations": configurations, "executions": count * configurations,
                     "db": str(db), "output": str(output), "command": command})
    return plan


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    cli.add_argument("--phase", choices=PHASES, default="smoke")
    cli.add_argument("--datasets", nargs="+", choices=DATASETS)
    cli.add_argument("--sample", type=int)
    cli.add_argument("--execute", action="store_true", help="Without this flag only audit and write a concrete run plan")
    cli.add_argument("--prepare", action="store_true", help="Prepare reduced corpora before planning")
    cli.add_argument("--model", help="Override generator checkpoint for a smoke/integration run")
    cli.add_argument("--model-version", help="Pin the generator revision")
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"))
    cli.add_argument("--freeze", action="store_true", help="Write an immutable config/code/data snapshot after dev selection")
    cli.add_argument("--continue-on-error", action="store_true")
    args = cli.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.model:
        config["model"]["model"] = args.model
        config["model"]["model-version"] = args.model_version
    elif args.model_version:
        config["model"]["model-version"] = args.model_version
    if args.device:
        config["model"]["device"] = args.device
    if args.prepare:
        from scripts.prepare_experiment import prepare
        prepare(Path(config["data_root"]), Path("data/upstream/processed_data.tar.gz"), seed=config["seed"])
    plan = build_plan(config, args.phase, args.datasets, args.sample)
    root = Path(config["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    frozen = {"config": config, "code_sha256": source_version(),
              "workflow_sha256": {p.name: sha256(p) for p in sorted(Path("scripts").glob("*experiment.py"))},
              "data_manifest_sha256": sha256(Path(config["data_root"]) / "manifest.json"),
              "selection": [{"dataset": p["dataset"], "questions": p["questions"]} for p in plan]}
    checkpoint = Path(config.get("adaptive", {}).get("classifier-checkpoint", ".checkpoints/adaptive-classifier"))
    requires_classifier = bool(set(config["phases"][args.phase]["systems"]) & {"adaptive", "trustrag"})
    if requires_classifier and (args.execute or args.freeze) and not checkpoint.is_dir():
        raise ValueError(f"Train or import the Adaptive-RAG classifier at {checkpoint} before this phase; see ADAPTIVE_RAG.md")
    if checkpoint.is_dir():
        from trustrag.adaptive import checkpoint_digest
        frozen["classifier_sha256"] = checkpoint_digest(checkpoint)
    freeze_path = root / "frozen.json"
    if args.freeze:
        if args.phase != "final":
            raise ValueError("Freeze the final plan after selecting settings on dev")
        if freeze_path.exists() and json.loads(freeze_path.read_text(encoding="utf-8")) != frozen:
            raise ValueError("Existing freeze differs; choose a new output_root")
        freeze_path.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    if args.phase in FROZEN_PHASES and args.execute:
        if not freeze_path.exists() or not matches_freeze(json.loads(freeze_path.read_text(encoding="utf-8")), frozen, args.phase):
            raise ValueError(f"{args.phase.capitalize()} requires a matching --freeze snapshot after dev selection")
    (root / f"{args.phase}-plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(json.dumps({"datasets": len(plan), "executions": sum(p["executions"] for p in plan),
                      "plan": str(root / f"{args.phase}-plan.json"), "execute": args.execute}, indent=2))
    if not args.execute:
        return 0
    environment = os.environ.copy()
    environment.setdefault("HF_HOME", str(Path(".checkpoints/huggingface").resolve()))
    environment.setdefault("NLTK_DATA", str(Path("nltk_data").resolve()))
    environment.setdefault("OMP_NUM_THREADS", "2")
    environment.setdefault("MKL_NUM_THREADS", "2")
    failed = []
    for job in plan:
        output = Path(job["output"])
        output.mkdir(parents=True, exist_ok=True)
        (output / "command.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
        print(f"Running {job['dataset']}: {job['executions']} executions", flush=True)
        # Stream output to console and preserve it on disk.
        with (output / "run.log").open("a", encoding="utf-8") as log:
            with subprocess.Popen(job["command"], env=environment, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                status = process.wait()
        if Path(job["db"]).exists():
            export(Path(job["db"]), output / "analysis")
        if status:
            failed.append(job["dataset"])
            if not args.continue_on_error:
                break
    (root / f"{args.phase}-status.json").write_text(json.dumps({"failed": failed}, indent=2), encoding="utf-8")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
