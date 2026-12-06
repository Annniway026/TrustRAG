"""Pool final/ablation results by question type (single-hop vs multi-hop) for small per-dataset samples.

Reads <root>/final/*/results.db and, if present, <root>/ablation/*/results.db, and writes <root>/pooled/:

- summary.csv: category x system x K metrics (quality, abstention, cost, latency relative to single-step)
- paired-bootstrap.csv: paired 95% bootstrap intervals for the system contrasts in CONTRASTS
- k-curve.csv: TrustRAG / verifier-only at K=0/1/2 on the ablation questions (K=1 taken from final)
- threshold-sweep.csv: the K=0 accept/abstain rule re-applied to the round-0 verifier scores recorded in the
  final runs, giving a risk-coverage curve without new model calls; k0-consistency.csv checks this against
  the real K=0 ablation runs at the frozen threshold
- tables.md: the main tables in Markdown

Questions are resampled jointly across the datasets in a category (no stratification, no multiplicity
adjustment). Only questions completed without error by both systems are paired.
"""

import argparse
import json
import random
from contextlib import closing
from pathlib import Path

from scripts.export_analysis import csv_rows
from trustrag.evaluation import CHAT_CALLS, accuracy, comparison_key, is_exact, token_f1
from trustrag.experiment import load_runs, open_existing

SINGLE_HOP = ("squad", "nq", "triviaqa")
MULTI_HOP = ("musique", "hotpotqa", "2wikimultihopqa")
CATEGORIES = {"single-hop": SINGLE_HOP, "multi-hop": MULTI_HOP, "all": SINGLE_HOP + MULTI_HOP}
SYSTEMS = ("no-retrieval", "single-step", "multi-step", "adaptive", "trustrag", "verifier-only")
VERIFYING = ("trustrag", "verifier-only")
# (system, baseline, what the difference isolates)
CONTRASTS = (
    ("trustrag", "adaptive", "verifier+correction on top of the router"),
    ("verifier-only", "single-step", "verifier+correction on fixed single-step retrieval"),
    ("trustrag", "verifier-only", "router given verification"),
    ("adaptive", "single-step", "router alone"),
    ("trustrag", "single-step", "full system vs standard RAG"),
    ("trustrag", "multi-step", "full system vs always multi-step"),
)
METRICS = ("em", "f1", "coverage", "answered_em")


def load(root, phase, compatibility=None):
    """Return ({(dataset, system, k): {question_id: row}}, {same key: threshold}), one run per configuration."""
    runs, thresholds, identities, verifying = {}, {}, {}, {}
    compatibility = {} if compatibility is None else compatibility
    for db in sorted((root / phase).glob("*/results.db")):
        with closing(open_existing(db)) as conn:
            for run_id, manifest, rows in load_runs(conn, []):
                settings = manifest["settings"]
                dataset = manifest["dataset"]
                # Never choose an arbitrary run from a database containing several experiments.
                # Questions may differ between datasets, but systems within one dataset must match.
                identity = comparison_key({"code_sha256": None, **manifest})
                shared = (dataset, "inference")
                # Ablation uses a smaller question sample, with the same inference setup.
                setup = identity[:2] + identity[3:]
                if shared in compatibility and compatibility[shared] != setup:
                    raise ValueError(f"Incompatible final/ablation experiments for {dataset}")
                compatibility[shared] = setup
                if dataset in identities and identities[dataset] != identity:
                    raise ValueError(f"Incompatible experiments in {phase}/{dataset}; use a separate output root")
                identities[dataset] = identity
                if settings["system"] in VERIFYING:
                    check = (settings["threshold"], manifest.get("minicheck"),
                             manifest.get("claim_conversion_version"))
                    if dataset in verifying and verifying[dataset] != check:
                        raise ValueError(f"Incompatible verifier settings in {phase}/{dataset}")
                    verifying[dataset] = check
                    shared = (dataset, "verifier")
                    if shared in compatibility and compatibility[shared] != check:
                        raise ValueError(f"Incompatible final/ablation verifier settings for {dataset}")
                    compatibility[shared] = check
                key = (manifest["dataset"], settings["system"], settings["k"])
                valid = {row["id"]: row for row in rows if not row["error"]}
                if key in runs:
                    raise ValueError(f"Several runs for {phase} {key}; select one experiment before pooling")
                runs[key] = valid
                thresholds[key] = settings["threshold"]
    return runs, thresholds


def answered(row):
    return bool(row["answer"])


def chat_calls(row):
    return sum(row["calls"].get(name, 0) for name in CHAT_CALLS)


def metric_values(rows):
    """Aggregate a list of rows; answered_em is None when nothing was answered."""
    n = len(rows)
    if not n:
        return None
    answered_rows = [r for r in rows if answered(r)]
    return {
        "n": n,
        "em": sum(is_exact(r["answer"], r["answers"]) for r in rows) / n,
        "f1": sum(token_f1(r["answer"], r["answers"]) for r in rows) / n,
        "acc": sum(accuracy(r["answer"], r["answers"]) for r in rows) / n,
        "coverage": len(answered_rows) / n,
        "answered_em": (sum(is_exact(r["answer"], r["answers"]) for r in answered_rows) / len(answered_rows)
                        if answered_rows else None),
        "chat_calls": sum(chat_calls(r) for r in rows) / n,
        "verifier_calls": sum(r["calls"].get("verifier", 0) for r in rows) / n,
        "retrievals": sum(r["calls"].get("retrieve", 0) for r in rows) / n,
        "mean_ms": sum(r["elapsed_ms"] for r in rows) / n,
    }


def category_rows(runs, datasets, system, k, ids=None):
    """Rows of one system across the datasets of a category, keyed by (dataset, question_id)."""
    output = {}
    for dataset in datasets:
        for qid, row in runs.get((dataset, system, k), {}).items():
            if ids is None or (dataset, qid) in ids:
                output[(dataset, qid)] = row
    return output


def system_k(system, final_k):
    return final_k if system in VERIFYING else 0


def bootstrap_difference(pairs, metric, iterations, seed):
    def value(sample, side):
        stats = metric_values([pair[side] for pair in sample])
        return stats[metric]

    point_a, point_b = value(pairs, 0), value(pairs, 1)
    if point_a is None or point_b is None:
        return None
    rng = random.Random(seed)
    deltas = []
    for _ in range(iterations):
        sample = rng.choices(pairs, k=len(pairs))
        a, b = value(sample, 0), value(sample, 1)
        if a is not None and b is not None:
            deltas.append(a - b)
    deltas.sort()
    return {"value": point_a, "baseline_value": point_b, "delta": point_a - point_b,
            "ci_low": deltas[int((len(deltas) - 1) * 0.025)], "ci_high": deltas[int((len(deltas) - 1) * 0.975)],
            "valid_resamples": len(deltas)}


def round0_decision(row, threshold):
    """The K=0 rule: keep the draft only if every main claim of the round-0 verification reaches the threshold.

    Condition claims never gate acceptance; claims recorded before roles existed count as main.
    """
    if not row["draft"] or not row["verifications"]:
        return None
    claims = [c for c in row["verifications"][0]["claims"] if c.get("role", "main") == "main"]
    supported = all(c["score"] is not None and c["score"] >= threshold for c in claims)
    return row["draft"] if supported else None


def fmt(value):
    if value is None:
        return ""
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def markdown(rows, columns):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(fmt(row.get(c)) for c in columns) + " |" for row in rows]
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--iterations", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--sweep", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    args = cli.parse_args()

    compatibility = {}
    final, _ = load(args.root, "final", compatibility)
    if not final:
        cli.error(f"No final results under {args.root / 'final'}")
    ablation, thresholds = load(args.root, "ablation", compatibility)
    final_ks = sorted({k for (_, system, k) in final if system in VERIFYING})
    if len(final_ks) != 1:
        cli.error(f"Expected one K for the verifying systems in final, found {final_ks}")
    final_k = final_ks[0]
    present = sorted({dataset for (dataset, _, _) in final})
    print("final datasets:", present, "| ablation datasets:", sorted({d for (d, _, _) in ablation}))

    summary, intervals, curve, sweep, consistency = [], [], [], [], []
    for category, datasets in CATEGORIES.items():
        datasets = [d for d in datasets if d in present]
        if not datasets:
            continue
        single = category_rows(final, datasets, "single-step", 0)
        for system in SYSTEMS:
            k = system_k(system, final_k)
            rows = category_rows(final, datasets, system, k)
            stats = metric_values(list(rows.values()))
            if not stats:
                continue
            overlap = rows.keys() & single.keys()
            base_ms = sum(single[q]["elapsed_ms"] for q in overlap)
            summary.append({"category": category, "datasets": "+".join(datasets), "system": system, "k": k, **stats,
                            "latency_vs_single_step": (sum(rows[q]["elapsed_ms"] for q in overlap) / base_ms
                                                       if base_ms else None)})

        for system, baseline, meaning in CONTRASTS:
            a = category_rows(final, datasets, system, system_k(system, final_k))
            b = category_rows(final, datasets, baseline, system_k(baseline, final_k))
            pairs = [(a[q], b[q]) for q in sorted(a.keys() & b.keys())]
            if not pairs:
                continue
            for metric in METRICS:
                result = bootstrap_difference(pairs, metric, args.iterations, args.seed)
                if result:
                    intervals.append({"category": category, "system": system, "baseline": baseline,
                                      "isolates": meaning, "metric": metric, "n": len(pairs), **result})

        # K curve on the ablation questions; K=1 (the frozen final budget) comes from the final runs.
        ablation_ids = {(d, qid) for (d, _, _), rows in ablation.items() if d in datasets for qid in rows}
        if ablation_ids:
            for system in VERIFYING:
                by_k = {k: category_rows(ablation, datasets, system, k) for (d, s, k) in ablation
                        if s == system and d in datasets}
                by_k[final_k] = category_rows(final, datasets, system, final_k, ablation_ids)
                common = set.intersection(*(set(rows) for rows in by_k.values()))
                for k in sorted(by_k):
                    stats = metric_values([by_k[k][q] for q in sorted(common)])
                    if stats:
                        curve.append({"category": category, "system": system, "k": k,
                                      "source": "final" if k == final_k else "ablation", **stats})

        # Risk-coverage: the K=0 rule re-applied to round-0 scores of the final verifying runs.
        for system in VERIFYING:
            rows = category_rows(final, datasets, system, final_k)
            drafts = list(rows.values())
            if not drafts:
                continue
            for t in args.sweep:
                decided = [{**r, "answer": round0_decision(r, t)} for r in drafts]
                stats = metric_values(decided)
                sweep.append({"category": category, "system": system, "threshold": t,
                              "n": stats["n"], "coverage": stats["coverage"], "em": stats["em"],
                              "f1": stats["f1"], "answered_em": stats["answered_em"]})
            no_check = metric_values([{**r, "answer": r["draft"]} for r in drafts])
            sweep.append({"category": category, "system": system, "threshold": "draft (no verifier)",
                          "n": no_check["n"], "coverage": no_check["coverage"], "em": no_check["em"],
                          "f1": no_check["f1"], "answered_em": no_check["answered_em"]})

    # Consistency of the derived K=0 rule with the real K=0 ablation runs, per dataset.
    for (dataset, system, k), real in sorted(ablation.items()):
        if k != 0:
            continue
        source = final.get((dataset, system, final_k), {})
        ids = sorted(real.keys() & source.keys())
        if not ids:
            continue
        threshold = thresholds[(dataset, system, k)]
        agree = sum(round0_decision(source[q], threshold) == real[q]["answer"] for q in ids)
        consistency.append({"dataset": dataset, "system": system, "threshold": threshold,
                            "n": len(ids), "agreement": agree / len(ids)})

    out = args.root / "pooled"
    out.mkdir(parents=True, exist_ok=True)
    csv_rows(out / "summary.csv", summary)
    csv_rows(out / "paired-bootstrap.csv", intervals)
    csv_rows(out / "k-curve.csv", curve)
    csv_rows(out / "threshold-sweep.csv", sweep)
    csv_rows(out / "k0-consistency.csv", consistency)
    sections = [
        "# Pooled results (reduced shared corpus; not official full-corpus numbers)\n",
        f"Final budget K={final_k}. Datasets: {', '.join(present)}.\n",
        "## Systems by question type\n",
        markdown(summary, ["category", "system", "k", "n", "em", "f1", "acc", "coverage", "answered_em",
                           "chat_calls", "retrievals", "latency_vs_single_step"]),
        "\n## Paired 95% bootstrap differences (system - baseline)\n",
        markdown(intervals, ["category", "system", "baseline", "metric", "n", "delta", "ci_low", "ci_high"]),
        "\n## Correction budget K (ablation questions)\n",
        markdown(curve, ["category", "system", "k", "source", "n", "em", "coverage", "answered_em", "chat_calls",
                         "mean_ms"]) if curve else "No ablation results yet.",
        "\n## Risk-coverage: K=0 rule re-applied to round-0 verifier scores\n",
        markdown(sweep, ["category", "system", "threshold", "n", "coverage", "em", "answered_em"]),
        "\n## Derived K=0 vs real K=0 runs\n",
        markdown(consistency, ["dataset", "system", "threshold", "n", "agreement"]) if consistency else "No K=0 ablation runs yet.",
    ]
    (out / "tables.md").write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "summary_rows": len(summary), "contrasts": len(intervals),
                      "k_curve_rows": len(curve), "consistency": consistency}, indent=2))


if __name__ == "__main__":
    main()
