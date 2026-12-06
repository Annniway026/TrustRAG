"""Plan or execute resumable offline RAGAS scoring for every dataset database."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/experiment"))
    cli.add_argument("--phase", choices=("smoke", "pilot", "dev", "final", "ablation"), default="final")
    cli.add_argument("--base-url", required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--model-version", required=True)
    cli.add_argument("--execute", action="store_true")
    args = cli.parse_args()
    databases = sorted((args.root / args.phase).glob("*/results.db"))
    if not databases:
        cli.error("No result databases found")
    commands = [[sys.executable, "-m", "trustrag", "faithfulness", "--db", str(db),
                 "--base-url", args.base_url, "--model", args.model,
                 "--model-version", args.model_version] for db in databases]
    plan = args.root / f"{args.phase}-judge-plan.json"
    plan.write_text(json.dumps(commands, indent=2), encoding="utf-8")
    print(f"Judge plan: {plan}; databases: {len(commands)}", flush=True)
    if args.execute:
        for db, command in zip(databases, commands):
            completed = subprocess.run(command, text=True, encoding="utf-8", stdout=subprocess.PIPE)
            (db.parent / "judge-result.json").write_text(completed.stdout, encoding="utf-8")
            print(completed.stdout, flush=True)
            if completed.returncode:
                return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
