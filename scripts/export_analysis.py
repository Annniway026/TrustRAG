"""Export report tables and final-round claim/evidence pairs for human review."""

import argparse
import csv
import json
from contextlib import closing
from pathlib import Path

from trustrag.evaluation import build_report
from trustrag.experiment import load_runs, open_existing


def csv_rows(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(db, output, judge_id=None):
    output.mkdir(parents=True, exist_ok=True)
    with closing(open_existing(db)) as conn:
        runs = list(load_runs(conn, []))
        faith = {}
        if judge_id:
            has_judges = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='judges'").fetchone()
            if not has_judges or not conn.execute("SELECT 1 FROM judges WHERE id = ?", (judge_id,)).fetchone():
                raise ValueError("Unknown judge ID")
            faith = dict(conn.execute("SELECT input_id, score FROM faithfulness WHERE judge_id = ?", (judge_id,)))
    report = build_report(runs, faith)
    if judge_id:
        report["judge_id"] = judge_id
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summaries = [{key: json.dumps(value) if isinstance(value, (dict, list)) else value
                  for key, value in row.items()} for row in report["summary"]]
    # Paired fields can be absent when there is no matching single-step run.
    fields = dict.fromkeys(key for row in summaries for key in row)
    csv_rows(output / "summary.csv", [{key: row.get(key) for key in fields} for row in summaries])
    csv_rows(output / "trustrag-vs-adaptive.csv", report["trustrag_vs_adaptive"])
    claims = []
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for run_id, manifest, rows in runs:
            for row in rows:
                stream.write(json.dumps({"run_id": run_id, "manifest": manifest, **row}, ensure_ascii=False) + "\n")
                if row["error"] or not row["verifications"]:
                    continue
                # Only the final evidence window is saved verbatim in each trace.
                # Export its matching verification round, never attach it to older claims.
                check = row["verifications"][-1]
                if check["passage_ids"] != [p["id"] for p in row["contexts"]]:
                    raise ValueError("Final verification and evidence window do not match")
                for index, claim in enumerate(check["claims"]):
                    claims.append({"run_id": run_id, "question_id": row["id"], "claim_index": index,
                                   "system": manifest["settings"]["system"], "round": check["round"],
                                   "question": row["question"], "candidate_answer": check["answer"],
                                   "claim": claim["claim"], "score": claim["score"],
                                   "predicted_supported": claim["supported"],
                                   "evidence": "\n\n".join(p["text"] for p in row["contexts"]),
                                   "human_supported": "", "notes": ""})
    csv_rows(output / "claims-for-review.csv", claims)
    return {"runs": len(runs), "final_round_claims": len(claims), "output": str(output)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--db", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--judge-id")
    args = cli.parse_args()
    print(json.dumps(export(args.db, args.output, args.judge_id), indent=2))


if __name__ == "__main__":
    main()
