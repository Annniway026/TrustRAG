"""Combine benchmark tables, paired bootstrap intervals, and human calibration."""

import argparse
import csv
import json
import random
from contextlib import closing
from pathlib import Path

from scripts.export_analysis import claim_review_rows, csv_rows, export
from trustrag.evaluation import comparison_key, is_exact, token_f1
from trustrag.experiment import load_runs, open_existing


def bootstrap(differences, iterations=2000, seed=42):
    if not differences or iterations < 1:
        raise ValueError("Bootstrap requires paired questions and positive iterations")
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(iterations))
    return {"n": n, "delta": sum(differences) / n,
            "ci_low": means[int((iterations - 1) * 0.025)],
            "ci_high": means[int((iterations - 1) * 0.975)]}


def paired_intervals(runs, iterations, seed):
    output = []
    for run_id, manifest, rows in runs:
        if manifest["settings"]["system"] != "trustrag":
            continue
        for baseline_id, baseline, baseline_rows in runs:
            if baseline["settings"]["system"] != "adaptive" or comparison_key(manifest) != comparison_key(baseline):
                continue
            a = {r["id"]: r for r in rows if not r["error"]}
            b = {r["id"]: r for r in baseline_rows if not r["error"]}
            ids = sorted(a.keys() & b.keys())
            if not ids:
                continue
            for metric, scorer in (("em", is_exact), ("f1", token_f1)):
                deltas = [float(scorer(a[q]["answer"], a[q]["answers"])) -
                          float(scorer(b[q]["answer"], b[q]["answers"])) for q in ids]
                output.append({"dataset": manifest["dataset"], "split": manifest["split"],
                               "run_id": run_id, "baseline_id": baseline_id,
                               "k": manifest["settings"]["k"], "threshold": manifest["settings"]["threshold"],
                               "metric": metric, "iterations": iterations, "seed": seed,
                               **bootstrap(deltas, iterations, seed)})
    return output


def calibration(paths, thresholds):
    labeled = []
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                value = row["human_supported"].strip().lower()
                if not value:
                    continue
                if value not in ("0", "1", "true", "false", "yes", "no"):
                    raise ValueError(f"{path}: invalid human_supported: {value}")
                labeled.append((float(row["score"]), value in ("1", "true", "yes")))
    output = []
    for threshold in thresholds:
        tp = sum(score >= threshold and gold for score, gold in labeled)
        fp = sum(score >= threshold and not gold for score, gold in labeled)
        fn = sum(score < threshold and gold for score, gold in labeled)
        tn = len(labeled) - tp - fp - fn
        output.append({"threshold": threshold, "labeled": len(labeled), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                       "precision": tp / (tp + fp) if tp + fp else None,
                       "recall": tp / (tp + fn) if tp + fn else None,
                       "agreement": (tp + tn) / len(labeled) if labeled else None})
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/experiment"))
    cli.add_argument("--phase", choices=("smoke", "pilot", "dev", "final", "ablation"), default="final")
    cli.add_argument("--judge-id")
    cli.add_argument("--labels", nargs="*", type=Path, default=[])
    cli.add_argument("--threshold", nargs="+", type=float, default=[0.4, 0.5, 0.6])
    cli.add_argument("--iterations", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if args.iterations < 1 or any(not 0 <= t <= 1 for t in args.threshold):
        cli.error("positive iterations and thresholds within [0, 1] required")
    databases = sorted((args.root / args.phase).glob("*/results.db"))
    if not databases and not args.labels:
        cli.error("No result databases or human labels found")
    summaries, intervals, claims, status = [], [], [], []
    for db in databases:
        output = db.parent / "analysis"
        export(db, output, args.judge_id)
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        summaries.extend(report["summary"])
        claim_path = output / "claims-review-sources.csv"
        if claim_path.exists():
            with claim_path.open(encoding="utf-8-sig", newline="") as stream:
                claims.extend({k: v for k, v in row.items() if k != "review_id"}
                              for row in csv.DictReader(stream))
        with closing(open_existing(db)) as conn:
            runs = list(load_runs(conn, []))
            intervals.extend(paired_intervals(runs, args.iterations, args.seed))
        status.append({"dataset": db.parent.name, "runs": len(report["summary"]),
                       "scheduled": sum(r["scheduled"] for r in report["summary"]),
                       "completed": sum(r["completed"] for r in report["summary"]),
                       "errors": sum(r["errors"] for r in report["summary"])})
    output = args.root / args.phase / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    fields = dict.fromkeys(key for row in summaries for key in row)
    csv_rows(output / "summary.csv", [{k: json.dumps(r.get(k)) if isinstance(r.get(k), (list, dict)) else r.get(k)
                                       for k in fields} for r in summaries])
    csv_rows(output / "paired-bootstrap.csv", intervals)
    # Keep the review template separate from manually annotated copies.
    review, sources = claim_review_rows(claims)
    csv_rows(output / "claims-template.csv", review)
    csv_rows(output / "claims-review-sources.csv", sources)
    csv_rows(output / "calibration.csv", calibration(args.labels, args.threshold))
    payload = {"status": status, "summary": summaries, "paired_bootstrap": intervals,
               "judge_id": args.judge_id, "interval_note": "95% percentile paired bootstrap, successful pairs only; no multiplicity adjustment"}
    (output / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = ["| Dataset | System | K | Threshold | EM | F1 | Acc | Errors |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        values = [row[k] for k in ("dataset", "system", "k", "threshold", "em", "f1", "acc", "errors")]
        lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in values) + " |")
    (output / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"databases": len(databases), "output": str(output), "status": status}, indent=2))


if __name__ == "__main__":
    main()
