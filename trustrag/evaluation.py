"""Compute paired QA and cost metrics from recorded experiment outputs."""

import re
import string
from collections import Counter
from statistics import mean, median

from .experiment import faithfulness_input, fingerprint

CHAT_CALLS = ("router", "draft", "reasoning", "claim_conversion", "repair_query", "revise")


def normalize(answer):
    text = answer.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def is_exact(answer, aliases):
    return bool(answer) and any(normalize(answer) == normalize(alias) for alias in aliases)


def token_f1(answer, aliases):
    if not answer:
        return 0.0
    tokens = normalize(answer).split()
    scores = []
    for alias in aliases:
        expected = normalize(alias).split()
        if not tokens or not expected:
            scores.append(float(tokens == expected))
        else:
            overlap = sum((Counter(tokens) & Counter(expected)).values())
            scores.append(2 * overlap / (len(tokens) + len(expected)))
    return max(scores)


def accuracy(answer, aliases):
    """Accept a normalized answer alias as a contiguous token span."""
    if not answer:
        return False
    response = f" {normalize(answer)} "
    return any(normalize(alias) and f" {normalize(alias)} " in response for alias in aliases)


def average(values):
    values = list(values)
    return mean(values) if values else None


def summarized(run_id, manifest, rows, faith):
    valid = [row for row in rows if not row["error"]]
    answered = [row for row in valid if row["answer"]]
    scored = [row for row in answered if row["contexts"]]
    faith_scores = [faith.get(fingerprint(faithfulness_input(row))) for row in scored]
    faith_scores = [score for score in faith_scores if score is not None]
    settings = manifest["settings"]
    stats = {
        "run_id": run_id, "dataset": manifest["dataset"], "split": manifest["split"],
        "system": settings["system"], "k": settings["k"], "threshold": settings["threshold"],
        "scheduled": len(manifest["questions"]), "completed": len(rows), "valid": len(valid),
        "errors": len(rows) - len(valid), "answered": len(answered), "abstained": len(valid) - len(answered),
        "coverage": len(answered) / len(valid) if valid else None,
        "abstention_rate": (len(valid) - len(answered)) / len(valid) if valid else None,
        "em": average(is_exact(row["answer"], row["answers"]) for row in valid),
        "f1": average(token_f1(row["answer"], row["answers"]) for row in valid),
        "acc": average(accuracy(row["answer"], row["answers"]) for row in valid),
        "answered_em": average(is_exact(row["answer"], row["answers"]) for row in answered),
        "faithfulness_candidates": len(scored), "faithfulness_scored": len(faith_scores),
        "faithfulness": average(faith_scores), "answers_without_context": len(answered) - len(scored),
        "retrievals": average(row["calls"].get("retrieve", 0) for row in valid),
        "retrieve_generate_steps": average(row["retrieve_generate_steps"] for row in valid),
        "chat_calls": average(sum(row["calls"].get(name, 0) for name in CHAT_CALLS) for row in valid),
        "verifier_calls": average(row["calls"].get("verifier", 0) for row in valid),
        "model_calls": average(sum(row["calls"].get(name, 0) for name in (*CHAT_CALLS, "verifier")) for row in valid),
        "claims_scored": average(row["calls"].get("claims_scored", 0) for row in valid),
        "correction_rounds": average(row["correction_rounds"] for row in valid),
        "mean_ms": average(row["elapsed_ms"] for row in valid),
        "median_ms": median(row["elapsed_ms"] for row in valid) if valid else None,
        "routes": dict(Counter(row["route"] for row in valid)),
        "stop_reasons": dict(Counter(row["reason"] for row in valid)),
        "draft_corrected": sum(not is_exact(row["draft"], row["answers"]) and
                               is_exact(row["answer"], row["answers"]) for row in valid),
        "draft_regressed": sum(is_exact(row["draft"], row["answers"]) and
                               not is_exact(row["answer"], row["answers"]) for row in valid),
    }
    return stats


def comparison_key(manifest):
    settings = manifest["settings"]
    return (
        manifest["dataset"], manifest["split"], manifest["questions_sha256"], manifest["backend"],
        encode_index_id(manifest), manifest["code_sha256"], settings["top_k"], settings["max_hops"],
        settings["max_context_chars"], manifest.get("base_url"), manifest.get("model"),
        manifest.get("model_version"), manifest.get("max_tokens"),
        manifest.get("dtype"), manifest.get("device"), manifest.get("max_input_tokens"),
        manifest.get("prompt_version"), manifest.get("router_decoding"), manifest.get("decoding"),
        fingerprint(manifest.get("role_output_limits")),
        settings.get("multi_top_k", 6), settings.get("max_paragraphs", 15),
        manifest.get("router"), fingerprint(manifest.get("classifier")),
    )


def encode_index_id(manifest):
    index = manifest["index"]
    return index["id"] if index else None


def successful(rows):
    return {row["id"]: row for row in rows if not row["error"]}


def latency_ratio(rows, baseline):
    current = successful(rows)
    reference = successful(baseline)
    overlap = sorted(current.keys() & reference.keys())
    numerator = sum(current[key]["elapsed_ms"] for key in overlap)
    denominator = sum(reference[key]["elapsed_ms"] for key in overlap)
    return len(overlap), numerator / denominator if denominator else None


def paired_accuracy(rows, baseline):
    current = successful(rows)
    reference = successful(baseline)
    overlap = sorted(current.keys() & reference.keys())
    counts = Counter()
    for key in overlap:
        before = is_exact(reference[key]["answer"], reference[key]["answers"])
        after = is_exact(current[key]["answer"], current[key]["answers"])
        counts[(before, after)] += 1
    return {"paired_n": len(overlap), "wrong_to_correct": counts[False, True],
            "correct_to_not_correct": counts[True, False], "stayed_correct": counts[True, True],
            "stayed_not_correct": counts[False, False],
            "trustrag_abstained": sum(current[key]["answer"] is None for key in overlap)}


def build_report(runs, faith):
    references = {"single-step": {}, "adaptive": {}}
    for run_id, manifest, rows in runs:
        system = manifest["settings"]["system"]
        if system in references:
            references[system].setdefault(comparison_key(manifest), []).append((run_id, rows))
    report = {"summary": [], "trustrag_vs_adaptive": []}
    for run_id, manifest, rows in runs:
        stats = summarized(run_id, manifest, rows, faith)
        key = comparison_key(manifest)
        single = references["single-step"].get(key, [])
        if len(single) == 1:
            baseline_id, baseline_rows = single[0]
            count, ratio = latency_ratio(rows, baseline_rows)
            stats.update(single_step_run_id=baseline_id, latency_paired_n=count, latency_vs_single_step=ratio)
        if stats["system"] == "trustrag":
            for baseline_id, baseline_rows in references["adaptive"].get(key, []):
                report["trustrag_vs_adaptive"].append({
                    "run_id": run_id, "adaptive_run_id": baseline_id, "dataset": stats["dataset"], "k": stats["k"],
                    **paired_accuracy(rows, baseline_rows),
                })
        report["summary"].append(stats)
    return report
