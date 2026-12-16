"""HTML rendering of six-system comparisons for the web demo (no Gradio dependency, so it is testable)."""

from html import escape

from .evaluation import accuracy

SYSTEMS = {
    "no-retrieval": ("No retrieval", "Answers from the model's own knowledge."),
    "single-step": ("Single-step", "One BM25 search, then answer."),
    "multi-step": ("Multi-step", "IRCoT: alternate retrieval and one reasoning sentence."),
    "adaptive": ("Adaptive-RAG", "Classifier picks direct, single-step or multi-step."),
    "trustrag": ("TrustRAG", "Adaptive retrieval + MiniCheck claim verification + correction."),
    "verifier-only": ("Verifier-only", "Single-step retrieval + verification and correction."),
}
ROUTE_LABELS = {"direct": "A · direct", "single": "B · single", "multi": "C · multi"}
REASONS = {
    "answered": "answered",
    "generator_abstained": "model abstained",
    "verified": "verified",
    "budget_exhausted": "abstained: correction budget used up",
    "no_progress": "abstained: correction made no progress",
    "no_evidence": "abstained: no evidence found",
}
STYLE = """
<style>
.tr-table{width:100%;border-collapse:collapse;font-size:14px}
.tr-table th,.tr-table td{padding:8px 10px;border-bottom:1px solid rgba(128,128,128,.25);text-align:left;vertical-align:top}
.tr-table th{font-weight:600;opacity:.8}
.tr-sys{font-weight:600}.tr-desc{font-size:12px;opacity:.65;font-weight:400}
.tr-answer{font-size:15px;font-weight:600}
.tr-badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12px;white-space:nowrap}
.tr-ok{background:rgba(34,160,90,.18)}.tr-warn{background:rgba(230,150,20,.22)}
.tr-bad{background:rgba(220,60,60,.2)}.tr-neutral{background:rgba(128,128,128,.18)}
.tr-num{font-variant-numeric:tabular-nums;white-space:nowrap}
.tr-card{border:1px solid rgba(128,128,128,.3);border-radius:8px;padding:4px 12px;margin:8px 0}
.tr-card summary{cursor:pointer;padding:6px 0;font-weight:600}
.tr-card h4{margin:10px 0 4px;font-size:13px;opacity:.8}
.tr-passage{font-size:13px;margin:4px 0;padding:6px 8px;border-left:3px solid rgba(128,128,128,.4);background:rgba(128,128,128,.06)}
.tr-pid{font-size:12px;opacity:.7}
.tr-claim{font-size:13px;margin:3px 0}
.tr-bar{display:inline-block;width:60px;height:8px;border-radius:4px;background:rgba(128,128,128,.25);vertical-align:middle;margin:0 6px}
.tr-bar span{display:block;height:100%;border-radius:4px}
.tr-note{font-size:12px;opacity:.7;margin-top:6px}
</style>
"""


def outcome(result):
    if result["error"]:
        return "error", "tr-bad"
    trace = result["trace"]
    reason = trace.get("reason") or "answered"
    label = REASONS.get(reason, reason)
    if reason == "verified":
        return label, "tr-ok"
    if trace.get("answer") is None:
        return label, "tr-warn"
    return label, "tr-neutral"


def retrievals(trace):
    return len(trace.get("searches") or [])


def model_calls(trace):
    calls = trace.get("calls") or {}
    return sum(count for name, count in calls.items() if name not in ("retrieve", "verifier", "claims_scored", "router"))


def correctness(answer, references):
    if not references:
        return ""
    if not answer:
        return '<span class="tr-badge tr-neutral">—</span>'
    if accuracy(answer, references):
        return '<span class="tr-badge tr-ok">✓ matches</span>'
    return '<span class="tr-badge tr-bad">✗ differs</span>'


def summary(results, references=(), pending=()):
    """One row per system: answer, outcome and cost. `pending` systems render as running."""
    head = ("<tr><th>System</th><th>Route</th><th>Answer</th>"
            + ("<th>Reference</th>" if references else "")
            + "<th>Outcome</th><th>Retrievals</th><th>Model calls</th><th>Corrections</th><th>Time</th></tr>")
    rows = []
    for result in results:
        trace = result["trace"]
        name, desc = SYSTEMS.get(result["system"], (result["system"], ""))
        label, css = outcome(result)
        answer = trace.get("answer")
        shown = escape(answer) if answer else '<span style="opacity:.55">(no answer)</span>'
        if trace.get("draft") and trace.get("draft") != answer:
            shown += f'<div class="tr-desc">draft: {escape(trace["draft"])}</div>'
        rows.append(
            f'<tr><td class="tr-sys">{escape(name)}<div class="tr-desc">{escape(desc)}</div></td>'
            f'<td>{escape(ROUTE_LABELS.get(trace.get("route"), trace.get("route") or "—"))}</td>'
            f'<td class="tr-answer">{shown}</td>'
            + (f"<td>{correctness(answer, references)}</td>" if references else "")
            + f'<td><span class="tr-badge {css}">{escape(label)}</span></td>'
            f'<td class="tr-num">{retrievals(trace)}</td><td class="tr-num">{model_calls(trace)}</td>'
            f'<td class="tr-num">{trace.get("correction_rounds", 0)}</td>'
            f'<td class="tr-num">{result.get("wall_ms", 0) / 1000:.1f}s</td></tr>')
    for system in pending:
        name, desc = SYSTEMS.get(system, (system, ""))
        cols = 8 if references else 7
        rows.append(f'<tr><td class="tr-sys">{escape(name)}<div class="tr-desc">{escape(desc)}</div></td>'
                    f'<td colspan="{cols}" style="opacity:.55">running…</td></tr>')
    note = ('<div class="tr-note">Steps shared between systems (for example the single-step draft that '
            'verifier-only also starts from) run once and are reused, so later systems can show shorter times. '
            'Retrievals and model calls count every logical step.</div>')
    return STYLE + f'<table class="tr-table">{head}{"".join(rows)}</table>' + note


def passage_html(passage_id, text, passages):
    meta = passages.get(passage_id, {})
    section = f" · {escape(meta['section'])}" if meta.get("section") else ""
    body = text.split("\n", 1)[-1] if text.startswith("Wikipedia Title:") else text
    return (f'<div class="tr-passage"><div class="tr-pid">{escape(passage_id)}{section}</div>'
            f"{escape(body[:600])}{'…' if len(body) > 600 else ''}</div>")


def claim_html(claim):
    score = claim.get("score")
    if score is None:
        bar = '<span class="tr-bar"></span>n/a'
    else:
        color = "rgb(34,160,90)" if claim.get("supported") else "rgb(220,60,60)"
        bar = (f'<span class="tr-bar"><span style="width:{score * 100:.0f}%;background:{color}"></span></span>'
               f"{score:.2f}")
    mark = "✓" if claim.get("supported") else "✗"
    role = "" if claim.get("role", "main") == "main" else ' <span class="tr-desc">(condition)</span>'
    return f'<div class="tr-claim">{mark}{bar} {escape(claim["claim"])}{role}</div>'


def details(results, passages=None):
    """Expandable per-system trace: searches, reasoning, evidence and claim verification."""
    passages = passages or {}
    cards = []
    for result in results:
        trace = result["trace"]
        name, _ = SYSTEMS.get(result["system"], (result["system"], ""))
        parts = []
        if result["error"]:
            parts.append(f'<h4>Error</h4><div class="tr-claim">{escape(result["error"])}</div>')
        if trace.get("searches"):
            items = "".join(
                f'<div class="tr-claim">[{escape(s["phase"])}] “{escape(s["query"])}” → '
                f'{len(s["ids"])} passages ({len(s["new_ids"])} new)</div>' for s in trace["searches"])
            parts.append(f"<h4>Searches</h4>{items}")
        if trace.get("reasoning"):
            steps = "".join(f'<div class="tr-claim">{i}. {escape(s)}</div>'
                            for i, s in enumerate(trace["reasoning"], 1))
            stop = f' <span class="tr-desc">(stopped: {escape(trace["retrieval_stop"])})</span>' \
                if trace.get("retrieval_stop") else ""
            parts.append(f"<h4>Reasoning chain{stop}</h4>{steps}")
        for check in trace.get("verifications") or []:
            claims = "".join(claim_html(c) for c in check["claims"]) or \
                f'<div class="tr-claim">{escape(check["status"])}</div>'
            answer = escape(check["answer"]) if check["answer"] else "(no answer)"
            parts.append(f'<h4>Verification round {check["round"]}: “{answer}”</h4>{claims}')
        contexts = trace.get("contexts") or []
        if contexts:
            shown = "".join(passage_html(c["id"], c["text"], passages) for c in contexts[:8])
            more = f'<div class="tr-note">+ {len(contexts) - 8} more passages</div>' if len(contexts) > 8 else ""
            parts.append(f"<h4>Evidence given to the model ({len(contexts)} passages)</h4>{shown}{more}")
        elif trace.get("route") == "direct":
            parts.append('<h4>Evidence</h4><div class="tr-claim">None: answered without retrieval.</div>')
        label, css = outcome(result)
        cards.append(f'<details class="tr-card"><summary>{escape(name)} '
                     f'<span class="tr-badge {css}">{escape(label)}</span></summary>{"".join(parts)}</details>')
    return STYLE + "".join(cards)


def page_info(corpus):
    if not corpus:
        return ""
    linked = ", ".join(escape(page["title"]) for page in corpus.get("linked_pages", []))
    url = escape(corpus.get("url") or "")
    return (f'<div class="tr-note">Corpus: <a href="{url}" target="_blank">{escape(corpus["title"])}</a> '
            f'(revision {escape(str(corpus.get("revid")))})'
            + (f" + linked pages: {linked}" if linked else "")
            + f' — {len(corpus["passages"])} passages, BM25.</div>')
