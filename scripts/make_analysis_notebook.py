"""Write TrustRAG_Analysis.ipynb: merge the three members' Colab results and
produce every table and figure used in the slides (sections 4, 5 and 7).

The notebook needs only pandas, numpy and matplotlib (preinstalled on Colab);
no GPU and no project code. It reads the result folders on Drive, or local
folders / result ZIPs downloaded from Drive.

    python -m scripts.make_analysis_notebook
"""

import json
from pathlib import Path

OUTPUT = Path("TrustRAG_Analysis.ipynb")
CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r"""
# TrustRAG: combined analysis of the three result folders

Reads the `final` and `ablation` results of member1 (SQuAD, HotpotQA), member2 (NQ, MuSiQue) and member3 (TriviaQA, 2Wiki), checks that they come from the same frozen setup, and builds the numbers for the slides:

| Section | Slide |
|---|---|
| 1. Load and integrity checks | — |
| 2. Setup facts | 12 Datasets and systems, 13 Hardware, software and protocol |
| 3. Main results and paired bootstrap | 14 Main results across six datasets |
| 4. Accuracy vs. cost, effect of K, risk–coverage, exit reasons | 15 Accuracy vs. cost, and the effect of K |
| 5. Worked examples | 10 Decompose and verify, 11 Correct or abstain |
| 6. Takeaways | 17 Conclusion |
| 7. Export | tables (CSV), figures (PNG) and `summary.md` |

CPU only. On Colab, choose "Run all"; locally, set `SOURCES` in step 0.
""")

md(r"""
## 0. Settings
On Colab the three folders are read from `MyDrive/TrustRAG/runs/`. If a teammate's folder lives in their Drive, add a shortcut to it in your `MyDrive/TrustRAG/runs/` first. Locally, list folders or the result ZIPs downloaded from Drive.
""")
code(r"""
import os, sys, json, re, shutil, sqlite3, string, tempfile, zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

EXPERIMENT_NAME = 'trustrag-officialcls-v1'
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    RUNS = Path('/content/drive/MyDrive/TrustRAG/runs')
    SOURCES = [RUNS / f'{EXPERIMENT_NAME}-member{i}' for i in (1, 2, 3)]
    OUTPUT = Path('/content/drive/MyDrive/TrustRAG/analysis') / EXPERIMENT_NAME
else:
    # Folders or result ZIPs; separated by os.pathsep in the environment variable.
    SOURCES = [Path(p) for p in os.environ.get('TRUSTRAG_SOURCES', '').split(os.pathsep) if p]
    OUTPUT = Path(os.environ.get('TRUSTRAG_ANALYSIS_OUTPUT', 'analysis-output'))

# If one database holds the same configuration twice (for example a re-run with another
# torch version), keep the run made with the pinned environment.
PREFERRED_TORCH = '2.6.0'
GPU_NOTE = 'NVIDIA L4 (24 GB), bf16'   # what the runs used; edit if different
BOOTSTRAP_ITERATIONS = 2000
SEED = 42
THRESHOLD = 0.5

SINGLE_HOP = ('squad', 'nq', 'triviaqa')
MULTI_HOP = ('musique', 'hotpotqa', '2wikimultihopqa')
DATASETS = SINGLE_HOP + MULTI_HOP
DATASET_LABEL = {'squad': 'SQuAD', 'nq': 'NQ', 'triviaqa': 'TriviaQA',
                 'musique': 'MuSiQue', 'hotpotqa': 'HotpotQA', '2wikimultihopqa': '2Wiki'}
SYSTEMS = ('no-retrieval', 'single-step', 'multi-step', 'adaptive', 'verifier-only', 'trustrag')
SYSTEM_LABEL = {'no-retrieval': 'No retrieval', 'single-step': 'Single-step', 'multi-step': 'Multi-step',
                'adaptive': 'Adaptive-RAG', 'verifier-only': 'Verifier-only', 'trustrag': 'TrustRAG'}
COLORS = {'no-retrieval': '#9e9e9e', 'single-step': '#4c78a8', 'multi-step': '#72b7b2',
          'adaptive': '#f58518', 'verifier-only': '#b279a2', 'trustrag': '#e45756'}
CHAT_CALLS = ('router', 'draft', 'reasoning', 'claim_conversion', 'repair_query', 'revise')

assert SOURCES, 'Set SOURCES (or TRUSTRAG_SOURCES) to the three result folders or ZIPs'
FIGURES = OUTPUT / 'figures'
TABLES = OUTPUT / 'tables'
for folder in (FIGURES, TABLES):
    folder.mkdir(parents=True, exist_ok=True)
print('Sources:', *SOURCES, sep='\n  ')
print('Output:', OUTPUT)
""")

md(r"""
## 1. Load and integrity checks
Each source must contain `frozen.json`. Freezes are compared exactly as the Colab merge step does (config without dtype/output root, code, workflow, data manifest and classifier hashes).
""")
code(r"""
def locate(source):
    source = Path(source)
    assert source.exists(), f'Not found: {source}'
    if source.suffix == '.zip':
        target = Path(tempfile.mkdtemp(prefix='trustrag-source-'))
        with zipfile.ZipFile(source) as archive:
            for entry in archive.infolist():
                assert (target / entry.filename).resolve().is_relative_to(target.resolve()), entry.filename
            archive.extractall(target)
        source = target
    roots = sorted({p.parent for p in source.rglob('frozen.json')})
    assert len(roots) == 1, f'{source}: expected one folder with frozen.json, found {roots}'
    return roots[0]

def comparable(freeze):
    config = json.loads(json.dumps(freeze['config']))
    config['model'].pop('dtype', None)
    config.pop('output_root', None)
    return (config, freeze['code_sha256'], freeze['workflow_sha256'],
            freeze['data_manifest_sha256'], freeze.get('classifier_sha256'))

ROOTS = [locate(s) for s in SOURCES]
FREEZES = {root.name: json.loads((root / 'frozen.json').read_text(encoding='utf-8')) for root in ROOTS}
reference = comparable(next(iter(FREEZES.values())))
for name, freeze in FREEZES.items():
    assert comparable(freeze) == reference, f'{name}: frozen config/code/classifier differs from the others'
    print(f"{name}: dtype={freeze['config']['model']['dtype']} datasets={[s['dataset'] for s in freeze['selection']]}")
print('All freezes are compatible.')

rows, manifests = [], {}
for root in ROOTS:
    for phase in ('final', 'ablation'):
        for db in sorted((root / phase).glob('*/results.db')):
            local = Path(tempfile.mkdtemp(prefix='trustrag-db-')) / 'results.db'
            shutil.copy2(db, local)   # never open SQLite directly on the Drive mount
            con = sqlite3.connect(local)
            runs = {rid: json.loads(m) for rid, m in con.execute('SELECT id, manifest FROM runs')}
            for rid, qid, status, payload in con.execute('SELECT run_id, question_id, status, payload FROM results'):
                manifest, p = runs[rid], json.loads(payload)
                settings = manifest['settings']
                manifests[rid] = manifest
                rows.append(dict(
                    source=root.name, phase=phase, dataset=manifest['dataset'], system=settings['system'],
                    k=settings['k'], threshold=settings['threshold'], torch=manifest.get('torch') or '',
                    run_id=rid, qid=qid, ok=status == 'ok' and not p.get('error'), error=p.get('error'),
                    question=p.get('question'), answers=p.get('answers') or [], answer=p.get('answer'),
                    draft=p.get('draft'), reason=p.get('reason'), route=p.get('route'),
                    calls=p.get('calls') or {}, elapsed_ms=p.get('elapsed_ms'),
                    correction_rounds=p.get('correction_rounds') or 0, verifications=p.get('verifications') or []))
            con.close()
RAW = pd.DataFrame(rows)
assert len(RAW), 'No results found under final/ or ablation/'

# Duplicate configurations: keep the pinned-environment run, refuse anything ambiguous.
dropped = []
for key, group in RAW.groupby(['phase', 'dataset', 'system', 'k']):
    run_ids = group.run_id.unique()
    if len(run_ids) > 1:
        keep = group[group.torch.str.startswith(PREFERRED_TORCH)].run_id.unique()
        assert len(keep) == 1, f'{key}: {len(run_ids)} runs and no unique torch {PREFERRED_TORCH} run; the dataset may appear in two sources'
        dropped += [(key, r, manifests[r].get('torch')) for r in run_ids if r != keep[0]]
for key, run_id, torch_version in dropped:
    print(f'Dropped duplicate run {run_id[:10]} for {key} (torch {torch_version})')
RAW = RAW[~RAW.run_id.isin({r for _, r, _ in dropped})].copy()

def check_counts(phase, systems, expected):
    table = (RAW[RAW.phase == phase].groupby(['dataset', 'system'])
             .agg(completed=('qid', 'size'), errors=('ok', lambda s: int((~s).sum()))))
    print(f'\n{phase}: expected {expected} questions per dataset and configuration')
    missing = [d for d in DATASETS if d not in table.index.get_level_values(0)]
    if missing:
        print('  MISSING datasets:', missing)
    issues = table[(table.completed % expected != 0) | (table.errors > 0)]
    print('  all complete, no errors' if issues.empty else issues.to_string())

check_counts('final', SYSTEMS, FREEZES[ROOTS[0].name]['config']['phases']['final']['sample'])
check_counts('ablation', ('trustrag', 'verifier-only'), FREEZES[ROOTS[0].name]['config']['phases']['ablation']['sample'])
torch_versions = RAW.groupby('dataset').torch.unique()
print('\nTorch per dataset:', {d: list(v) for d, v in torch_versions.items()})
""")

md(r"""
### Scoring
Identical to `trustrag/evaluation.py`: SQuAD-style normalisation; EM, token F1 and accuracy (gold alias as a contiguous span). Abstentions score 0; failed runs (errors) are excluded, as in the per-member reports.
""")
code(r"""
def normalize(answer):
    text = str(answer).lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())

def is_exact(answer, aliases):
    return isinstance(answer, str) and bool(answer) and any(normalize(answer) == normalize(a) for a in aliases)

def token_f1(answer, aliases):
    if not isinstance(answer, str) or not answer:
        return 0.0
    tokens, best = normalize(answer).split(), 0.0
    for alias in aliases:
        expected = normalize(alias).split()
        if not tokens or not expected:
            best = max(best, float(tokens == expected))
            continue
        overlap = sum((Counter(tokens) & Counter(expected)).values())
        best = max(best, 2 * overlap / (len(tokens) + len(expected)))
    return best

def accuracy(answer, aliases):
    if not isinstance(answer, str) or not answer:
        return False
    response = f' {normalize(answer)} '
    return any(normalize(a) and f' {normalize(a)} ' in response for a in aliases)

def gate_score(verification):
    # Acceptance needs every main claim supported, so the gate is the minimum main-claim score.
    if not verification or verification.get('status') == 'no_evidence':
        return 0.0
    mains = [c for c in verification.get('claims', []) if c.get('role') == 'main']
    return min((c['score'] if c.get('score') is not None else 0.0) for c in mains) if mains else 0.0

V = RAW[RAW.ok].copy()
# pandas turns a missing answer (abstention) into NaN; make it None so it is falsy.
for column in ('answer', 'draft'):
    V[column] = pd.Series([x if isinstance(x, str) and x else None for x in V[column]], index=V.index, dtype=object)
V['answers'] = V.answers.apply(lambda xs: [str(x) for x in xs])
V['hop'] = np.where(V.dataset.isin(SINGLE_HOP), 'single-hop', 'multi-hop')
V['answered'] = [isinstance(a, str) and bool(a) for a in V.answer]
V['em'] = [float(is_exact(a, g)) for a, g in zip(V.answer, V.answers)]
V['f1'] = [token_f1(a, g) for a, g in zip(V.answer, V.answers)]
V['acc'] = [float(accuracy(a, g)) for a, g in zip(V.answer, V.answers)]
V['draft_em'] = [float(is_exact(d, g)) for d, g in zip(V.draft, V.answers)]
V['chat_calls'] = V.calls.apply(lambda c: sum(c.get(n, 0) for n in CHAT_CALLS))
V['model_calls'] = V.chat_calls + V.calls.apply(lambda c: c.get('verifier', 0))
V['retrievals'] = V.calls.apply(lambda c: c.get('retrieve', 0))
V['seconds'] = V.elapsed_ms / 1000
V['gate0'] = V.verifications.apply(lambda vs: gate_score(vs[0]) if vs else np.nan)
FINAL = V[V.phase == 'final']
ABLATION = V[V.phase == 'ablation']
ERRORS = RAW[~RAW.ok]
print(f'{len(FINAL)} valid final rows, {len(ABLATION)} valid ablation rows, {len(ERRORS)} errors excluded')
if len(ERRORS):
    display(ERRORS.groupby(['phase', 'dataset', 'system']).error.agg(lambda e: Counter(str(x)[:60] for x in e)).to_frame())
""")

md(r"""
## 2. Setup facts (slides 12–13)
""")
code(r"""
setup = []
for d in DATASETS:
    sub = RAW[RAW.dataset == d]
    if sub.empty:
        continue
    index = manifests[sub.run_id.iloc[0]].get('index') or next(
        (manifests[r]['index'] for r in sub.run_id.unique() if manifests[r].get('index')), {})
    setup.append({'dataset': DATASET_LABEL[d], 'type': 'single-hop' if d in SINGLE_HOP else 'multi-hop',
                  'corpus passages': index.get('count'),
                  'final questions': FINAL[FINAL.dataset == d].qid.nunique(),
                  'ablation questions': ABLATION[ABLATION.dataset == d].qid.nunique()})
SETUP = pd.DataFrame(setup)
display(SETUP)

any_manifest = manifests[FINAL[FINAL.system == 'trustrag'].run_id.iloc[0]]
environments = {root.name: json.loads((root / 'environment.json').read_text()) for root in ROOTS
                if (root / 'environment.json').exists()}
config = FREEZES[ROOTS[0].name]['config']
print('Hardware:', GPU_NOTE, '(Google Colab)')
print('Generator:', any_manifest['model'], '@', any_manifest['model_version'][:12], '| decoding:', any_manifest['decoding'],
      '| dtype:', any_manifest['dtype'], '| max input tokens:', any_manifest['max_input_tokens'])
print('Verifier: MiniCheck', any_manifest['minicheck'], '| router:', any_manifest['router'],
      '(T5-large,', any_manifest['classifier']['protocol'] + ')')
print('Software per source:')
for name, env in environments.items():
    print(f'  {name}:', ', '.join(f'{k} {v}' for k, v in env.items()))
print('Retrieval:', config['retrieval'])
print('Protocol: final', config['phases']['final']['sample'], 'questions/dataset, K =', config['phases']['final']['k'],
      ', tau =', config['phases']['final']['threshold'], '| ablation', config['phases']['ablation']['sample'],
      'questions, K =', config['phases']['ablation']['k'])
SETUP.to_csv(TABLES / 'setup_datasets.csv', index=False)
""")

md(r"""
### Router decisions (Adaptive-RAG and TrustRAG share them)
""")
code(r"""
ROUTES = (FINAL[FINAL.system == 'adaptive'].groupby('dataset').route.value_counts().unstack(fill_value=0)
          .reindex(index=[d for d in DATASETS if d in FINAL.dataset.unique()], columns=['direct', 'single', 'multi'], fill_value=0))
ROUTES.index = [DATASET_LABEL[d] for d in ROUTES.index]
display(ROUTES)
ROUTES.to_csv(TABLES / 'router_routes.csv')
""")

md(r"""
## 3. Main results (slide 14)
Per dataset and pooled (single-hop, multi-hop, all; micro-averaged over questions). `LLM calls` counts generator and router calls; `model calls` adds MiniCheck. `latency×` is total time relative to single-step on the same questions.
""")
code(r"""
def latency_ratio(frame, system):
    a = frame[frame.system == system].set_index(['dataset', 'qid']).seconds
    b = frame[frame.system == 'single-step'].set_index(['dataset', 'qid']).seconds
    both = a.index.intersection(b.index)
    return a[both].sum() / b[both].sum() if len(both) else np.nan

def summarize(frame, group_label):
    out = []
    for system in SYSTEMS:
        sub = frame[frame.system == system]
        if sub.empty:
            continue
        answered = sub[sub.answered]
        out.append({'group': group_label, 'system': system, 'n': len(sub),
                    'EM': sub.em.mean(), 'F1': sub.f1.mean(), 'Acc': sub.acc.mean(),
                    'abstention': 1 - sub.answered.mean(),
                    'answered EM': answered.em.mean() if len(answered) else np.nan,
                    'LLM calls': sub.chat_calls.mean(), 'model calls': sub.model_calls.mean(),
                    'retrievals': sub.retrievals.mean(), 'mean s': sub.seconds.mean(),
                    'latency×': latency_ratio(frame, system)})
    return out

present = [d for d in DATASETS if d in FINAL.dataset.unique()]
groups = [(DATASET_LABEL[d], FINAL[FINAL.dataset == d]) for d in present]
groups += [('Single-hop', FINAL[FINAL.hop == 'single-hop']), ('Multi-hop', FINAL[FINAL.hop == 'multi-hop']), ('All', FINAL)]
MAIN = pd.DataFrame([row for label, frame in groups if len(frame) for row in summarize(frame, label)])
display(MAIN.round(3))
MAIN.to_csv(TABLES / 'main_results.csv', index=False)

# Compact slide table: EM per dataset (rows = systems), abstention in parentheses for verifying systems.
def cell(r):
    text = f"{r['EM']:.2f}"
    return text + (f" ({r['abstention']:.0%})" if r['system'] in ('verifier-only', 'trustrag') else '')
SLIDE14 = MAIN.assign(value=MAIN.apply(cell, axis=1)).pivot(index='system', columns='group', values='value')
SLIDE14 = SLIDE14.reindex(index=[s for s in SYSTEMS if s in SLIDE14.index],
                          columns=[g for g, _ in groups if g in SLIDE14.columns])
SLIDE14.index = [SYSTEM_LABEL[s] for s in SLIDE14.index]
display(Markdown('**EM per dataset** (verifying systems: abstention rate in parentheses)'))
display(SLIDE14)
SLIDE14.to_csv(TABLES / 'slide14_em_table.csv')
""")

code(r"""
fig, ax = plt.subplots(figsize=(11, 4.2))
labels = [DATASET_LABEL[d] for d in present] + ['Single-hop', 'Multi-hop', 'All']
width = 0.8 / len(SYSTEMS)
for i, system in enumerate(SYSTEMS):
    values = [MAIN[(MAIN.group == g) & (MAIN.system == system)].EM.squeeze() if len(MAIN[(MAIN.group == g) & (MAIN.system == system)]) else np.nan for g in labels]
    ax.bar(np.arange(len(labels)) + (i - (len(SYSTEMS) - 1) / 2) * width, values, width, label=SYSTEM_LABEL[system], color=COLORS[system])
ax.set_xticks(np.arange(len(labels)), labels)
ax.axvline(len(present) - 0.5, color='black', lw=0.8, ls=':')
ax.set_ylabel('Exact match')
ax.set_title('EM by dataset and system (final, abstentions count as wrong)')
ax.legend(ncol=6, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.1), frameon=False)
fig.tight_layout()
fig.savefig(FIGURES / 'slide14_em_by_dataset.png', dpi=200)
plt.show()
""")

md(r"""
### Paired bootstrap, 95% CI (slide 14)
Differences on the same questions; pooled groups resample within each dataset (stratified). A CI that excludes 0 is marked `*`.
""")
code(r"""
COMPARISONS = [('trustrag', 'adaptive'), ('verifier-only', 'single-step'), ('adaptive', 'single-step'),
               ('adaptive', 'multi-step'), ('multi-step', 'single-step')]
rng = np.random.default_rng(SEED)

def paired_bootstrap(frame, a, b, metric):
    A = frame[frame.system == a].set_index(['dataset', 'qid'])[metric]
    B = frame[frame.system == b].set_index(['dataset', 'qid'])[metric]
    both = A.index.intersection(B.index)
    if not len(both):
        return None
    diff = (A[both] - B[both]).astype(float)
    strata = [diff.xs(d, level=0).to_numpy() for d in diff.index.get_level_values(0).unique()]
    total = sum(len(s) for s in strata)
    boot = np.zeros(BOOTSTRAP_ITERATIONS)
    for s in strata:
        boot += s[rng.integers(0, len(s), (BOOTSTRAP_ITERATIONS, len(s)))].sum(axis=1)
    boot /= total
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'n': total, 'delta': diff.mean(), 'ci_low': lo, 'ci_high': hi, 'significant': lo > 0 or hi < 0}

boot_rows = []
for label, frame in groups:
    for a, b in COMPARISONS:
        for metric in ('em', 'f1'):
            result = paired_bootstrap(frame, a, b, metric)
            if result:
                boot_rows.append({'group': label, 'comparison': f'{SYSTEM_LABEL[a]} − {SYSTEM_LABEL[b]}', 'metric': metric.upper(), **result})
BOOT = pd.DataFrame(boot_rows)
BOOT['result'] = BOOT.apply(lambda r: f"{r.delta:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]" + (' *' if r.significant else ''), axis=1)
display(BOOT[BOOT.metric == 'EM'].pivot(index='comparison', columns='group', values='result')
        .reindex(columns=[g for g, _ in groups]))
BOOT.to_csv(TABLES / 'paired_bootstrap.csv', index=False)
""")

md(r"""
## 4. Accuracy vs. cost, effect of K, risk–coverage (slide 15)
### 4a. F1 against LLM calls per question
""")
code(r"""
from matplotlib.patches import Patch

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, cost, xlabel in ((axes[0], 'LLM calls', 'LLM calls per question'), (axes[1], 'latency×', 'Latency relative to single-step')):
    for group, marker in (('Single-hop', 'o'), ('Multi-hop', 's')):
        sub = MAIN[MAIN.group == group]
        for _, r in sub.iterrows():
            ax.scatter(r[cost], r['F1'], color=COLORS[r['system']], marker=marker, s=70, edgecolor='black', lw=0.5)
    ax.set_xlabel(xlabel)
    ax.grid(alpha=0.3)
axes[0].set_ylabel('F1 (abstention = 0)')
# Colour encodes the system and shape the hop type, so the two legends use neutral stand-ins:
# colour patches (no shape) for systems, hollow black shapes (no colour) for hop types.
system_handles = [Patch(facecolor=COLORS[s], edgecolor='black', lw=0.5, label=SYSTEM_LABEL[s]) for s in SYSTEMS]
hop_handles = [plt.Line2D([], [], marker=m, ls='', markersize=8, markerfacecolor='white', markeredgecolor='black',
                          label=g) for g, m in (('Single-hop', 'o'), ('Multi-hop', 's'))]
fig.legend(handles=system_handles, ncol=len(SYSTEMS), fontsize=8, loc='lower left', bbox_to_anchor=(0.01, 0.0),
           frameon=False, title='System (colour)', title_fontsize=8)
fig.legend(handles=hop_handles, ncol=2, fontsize=8, loc='lower right', bbox_to_anchor=(0.99, 0.0),
           frameon=False, title='Hop type (shape)', title_fontsize=8)
fig.suptitle('Accuracy vs. cost (final, pooled by hop type)')
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(FIGURES / 'slide15_f1_vs_cost.png', dpi=200)
plt.show()
display(MAIN[MAIN.group.isin(['Single-hop', 'Multi-hop', 'All'])][['group', 'system', 'F1', 'LLM calls', 'model calls', 'latency×']]
        .round(3))
""")

md(r"""
### 4b. Effect of the correction budget K
K=0 and K=2 come from the ablation (30 questions per dataset); K=1 is the final run restricted to the **same** questions.
""")
code(r"""
keys = set(zip(ABLATION.dataset, ABLATION.qid))
in_ablation = np.array([k in keys for k in zip(FINAL.dataset, FINAL.qid)], dtype=bool)
k1 = FINAL[FINAL.system.isin(['trustrag', 'verifier-only']).to_numpy() & in_ablation]
KDATA = pd.concat([ABLATION, k1])
k_rows = []
for (hop, system, k), sub in pd.concat([KDATA, KDATA.assign(hop='all')]).groupby(['hop', 'system', 'k']):
    answered = sub[sub.answered]
    k_rows.append({'group': hop, 'system': system, 'K': k, 'n': len(sub), 'EM': sub.em.mean(), 'F1': sub.f1.mean(),
                   'coverage': sub.answered.mean(), 'answered EM': answered.em.mean() if len(answered) else np.nan,
                   'model calls': sub.model_calls.mean(), 'correction rounds': sub.correction_rounds.mean()})
KCURVE = pd.DataFrame(k_rows)
if ABLATION.empty:
    print('No ablation results found.')
else:
    print('Ablation datasets:', sorted(ABLATION.dataset.unique()))
    display(KCURVE.round(3))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, metric in zip(axes, ('EM', 'coverage', 'answered EM')):
        for system in ('trustrag', 'verifier-only'):
            for group, style in (('all', '-'), ('single-hop', '--'), ('multi-hop', ':')):
                sub = KCURVE[(KCURVE.system == system) & (KCURVE.group == group)].sort_values('K')
                ax.plot(sub.K, sub[metric], style, marker='o', color=COLORS[system],
                        label=f'{SYSTEM_LABEL[system]} ({group})')
        ax.set_xticks([0, 1, 2])
        ax.set_xlabel('K (correction rounds)')
        ax.set_title(metric)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / 'slide15_k_curve.png', dpi=200)
    plt.show()
KCURVE.to_csv(TABLES / 'k_curve.csv', index=False)
""")

md(r"""
### 4c. Risk–coverage curve and threshold sensitivity
Uses the **round-0** MiniCheck scores already stored for every final question: at threshold τ the draft is kept if all its main claims score ≥ τ, otherwise the system abstains. This is exactly the K=0 (verify-only) policy, so it can be replayed offline for any τ without re-running models; K≥1 corrections cannot be replayed. The sanity check compares the replay at τ=0.5 with the real K=0 ablation runs.
""")
code(r"""
def replay(frame, tau):
    keep = frame.gate0 >= tau
    return keep, (frame.draft_em * keep)

check = ABLATION[ABLATION.k == 0]
if len(check):
    keep, _ = replay(check, THRESHOLD)
    print(f'Replay agrees with the real K=0 runs on {(keep == check.answered).mean():.1%} of {len(check)} questions')

taus = np.round(np.linspace(0, 1, 101), 2)
rc_rows = []
for system, base in (('trustrag', 'adaptive'), ('verifier-only', 'single-step')):
    for group in ('all', 'single-hop', 'multi-hop'):
        sub = FINAL[(FINAL.system == system) & ((FINAL.hop == group) | (group == 'all'))]
        if sub.empty:
            continue
        for tau in taus:
            keep, correct = replay(sub, tau)
            rc_rows.append({'system': system, 'group': group, 'tau': tau, 'coverage': keep.mean(),
                            'selective EM': sub.draft_em[keep].mean() if keep.any() else np.nan,
                            'overall EM': correct.mean()})
RC = pd.DataFrame(rc_rows)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, system, base in ((axes[0], 'trustrag', 'adaptive'), (axes[1], 'verifier-only', 'single-step')):
    for group, style in (('all', '-'), ('single-hop', '--'), ('multi-hop', ':')):
        sub = RC[(RC.system == system) & (RC.group == group)]
        if sub.empty:
            continue
        ax.plot(sub.coverage, sub['selective EM'], style, color=COLORS[system], label=f'replay τ sweep ({group})')
        at = sub[sub.tau == THRESHOLD].iloc[0]
        ax.scatter(at.coverage, at['selective EM'], color=COLORS[system], edgecolor='black', zorder=3)
    real = MAIN[(MAIN.group == 'All') & (MAIN.system == system)].iloc[0]
    ax.scatter(1 - real['abstention'], real['answered EM'],
               marker='*', s=200, color=COLORS[system], edgecolor='black', zorder=4, label=f'{SYSTEM_LABEL[system]} K=1 (actual)')
    b = MAIN[(MAIN.group == 'All') & (MAIN.system == base)].iloc[0]
    ax.scatter(1, b['EM'], marker='D', s=70, color=COLORS[base], edgecolor='black', zorder=4, label=f'{SYSTEM_LABEL[base]} (no abstention)')
    ax.set_xlabel('Coverage (share of questions answered)')
    ax.set_ylabel('EM on answered questions')
    ax.set_title(f'{SYSTEM_LABEL[system]}: risk–coverage (dot: τ={THRESHOLD})')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIGURES / 'slide15_risk_coverage.png', dpi=200)
plt.show()

THRESHOLDS = (RC[RC.tau.isin([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) & (RC.group == 'all')]
              .pivot(index='tau', columns='system', values=['coverage', 'selective EM', 'overall EM']))
display(Markdown('**Threshold sensitivity (K=0 replay, all datasets)**'))
display(THRESHOLDS.round(3))
RC.to_csv(TABLES / 'risk_coverage.csv', index=False)
THRESHOLDS.to_csv(TABLES / 'threshold_sensitivity.csv')
""")

md(r"""
### 4d. Exit reasons and what the abstentions removed
For TrustRAG (final, K=1): why each question stopped, whether an abstention removed a wrong or a correct draft, and whether correction changed the outcome.
""")
code(r"""
TR = FINAL[FINAL.system == 'trustrag']
REASONS = TR.groupby('dataset').reason.value_counts().unstack(fill_value=0)
REASONS = REASONS.reindex(index=[d for d in DATASETS if d in REASONS.index],
                          columns=[c for c in ('verified', 'budget_exhausted', 'no_progress', 'no_evidence') if c in REASONS.columns]
                          + [c for c in REASONS.columns if c not in ('verified', 'budget_exhausted', 'no_progress', 'no_evidence')])
fig, ax = plt.subplots(figsize=(8, 3.6))
bottom = np.zeros(len(REASONS))
palette = {'verified': '#54a24b', 'budget_exhausted': '#e45756', 'no_progress': '#f58518', 'no_evidence': '#9e9e9e'}
for reason in REASONS.columns:
    ax.bar([DATASET_LABEL[d] for d in REASONS.index], REASONS[reason], bottom=bottom, label=reason, color=palette.get(reason))
    bottom += REASONS[reason].to_numpy()
ax.set_ylabel('Questions')
ax.set_title('TrustRAG exit reasons (final, K=1)')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / 'slide15_exit_reasons.png', dpi=200)
plt.show()

def outcome(r):
    if not r.answered:
        return 'abstained: draft was correct' if r.draft_em else 'abstained: draft was wrong'
    if r.em and not r.draft_em:
        return 'answered: corrected (wrong → right)'
    if r.draft_em and not r.em:
        return 'answered: regressed (right → wrong)'
    return 'answered: correct' if r.em else 'answered: wrong'
OUTCOMES = (pd.concat([TR, TR.assign(dataset='all')]).assign(outcome=lambda f: f.apply(outcome, axis=1))
            .groupby('dataset').outcome.value_counts().unstack(fill_value=0))
OUTCOMES = OUTCOMES.reindex([d for d in (*DATASETS, 'all') if d in OUTCOMES.index])
display(REASONS.rename(index=DATASET_LABEL))
display(OUTCOMES.rename(index=DATASET_LABEL))
REASONS.to_csv(TABLES / 'exit_reasons.csv')
OUTCOMES.to_csv(TABLES / 'abstention_outcomes.csv')
""")

md(r"""
## 5. Worked examples (slides 10–11)
One real TrustRAG case per outcome, with claims and MiniCheck scores per round.
""")
code(r"""
def show(r, title):
    lines = [f'**{title}** ({DATASET_LABEL[r.dataset]}, route={r.route}, exit={r.reason})',
             f'- Question: {r.question}', f'- Gold: {r.answers[:3]}', f'- Draft: {r.draft}']
    for v in r.verifications:
        claims = '; '.join(f"[{c.get('role')}] {c.get('claim')} → " + ('no evidence' if c.get('score') is None else f"{c['score']:.2f}")
                           for c in v.get('claims', []))
        lines.append(f"- Round {v.get('round')}: answer = {v.get('answer')} | {v.get('status')} | {claims}")
    lines.append(f'- Final answer: {r.answer if r.answer else "(abstained)"}')
    display(Markdown('\n'.join(lines)))

TRX = TR.assign(outcome=TR.apply(outcome, axis=1))
for title, condition in (
        ('Verified on the first check', (TRX.reason == 'verified') & (TRX.correction_rounds == 0) & (TRX.em == 1)),
        ('Corrected after one repair round', TRX.outcome == 'answered: corrected (wrong → right)'),
        ('Good abstention: a wrong draft was blocked', TRX.outcome == 'abstained: draft was wrong'),
        ('False abstention: a correct draft scored below τ', TRX.outcome == 'abstained: draft was correct')):
    picked = TRX[condition]
    if len(picked):
        show(picked.iloc[0], f'{title} — {len(picked)} such questions')
    else:
        print(f'{title}: none')
""")

md(r"""
## 6. Takeaways (slide 17)
Generated from the tables above; edit the wording for the slide.
""")
code(r"""
def get(group, system, column):
    sub = MAIN[(MAIN.group == group) & (MAIN.system == system)]
    return sub[column].iloc[0] if len(sub) else np.nan

def boot(group, comparison):
    sub = BOOT[(BOOT.group == group) & (BOOT.comparison == comparison) & (BOOT.metric == 'EM')]
    return sub.result.iloc[0] if len(sub) else 'n/a'

lost = OUTCOMES.loc['all'].get('abstained: draft was correct', 0) if 'all' in OUTCOMES.index else 0
blocked = OUTCOMES.loc['all'].get('abstained: draft was wrong', 0) if 'all' in OUTCOMES.index else 0
corrected = OUTCOMES.loc['all'].get('answered: corrected (wrong → right)', 0) if 'all' in OUTCOMES.index else 0
rc_all = RC[(RC.system == 'trustrag') & (RC.group == 'all')].set_index('tau')
def rc(tau, column):
    return rc_all[column].get(tau, np.nan)
text = f'''
1. **Routing pays off.** Adaptive-RAG reaches EM {get('All', 'adaptive', 'EM'):.3f} vs. {get('All', 'multi-step', 'EM'):.3f} for always-multi-step at {get('All', 'adaptive', 'latency×'):.1f}× vs. {get('All', 'multi-step', 'latency×'):.1f}× single-step latency (multi-hop: {get('Multi-hop', 'adaptive', 'latency×'):.1f}× vs. {get('Multi-hop', 'multi-step', 'latency×'):.1f}×).
2. **Verification trades coverage for precision.** TrustRAG answers {1 - get('All', 'trustrag', 'abstention'):.0%} of questions (single-hop {1 - get('Single-hop', 'trustrag', 'abstention'):.0%}, multi-hop {1 - get('Multi-hop', 'trustrag', 'abstention'):.0%}); EM on answered questions is {get('All', 'trustrag', 'answered EM'):.3f} vs. {get('All', 'adaptive', 'EM'):.3f} for Adaptive-RAG.
3. **Overall EM drops at τ={THRESHOLD}.** TrustRAG − Adaptive-RAG EM: {boot('All', 'TrustRAG − Adaptive-RAG')} (single-hop {boot('Single-hop', 'TrustRAG − Adaptive-RAG')}, multi-hop {boot('Multi-hop', 'TrustRAG − Adaptive-RAG')}). Abstentions blocked {blocked} wrong drafts but also {lost} correct ones; correction turned {corrected} wrong drafts into right answers.
4. **Cost of trust.** TrustRAG adds {get('All', 'trustrag', 'model calls') - get('All', 'adaptive', 'model calls'):.2f} model calls per question over Adaptive-RAG ({get('All', 'trustrag', 'latency×'):.2f}× vs. {get('All', 'adaptive', 'latency×'):.2f}× single-step latency).
5. **The verifier separates right from wrong drafts only weakly.** In the K=0 replay, raising τ from 0 to 0.9 lowers TrustRAG's overall EM from {rc(0.0, 'overall EM'):.3f} to {rc(0.9, 'overall EM'):.3f}, while EM on answered questions only moves from {rc(0.0, 'selective EM'):.3f} to {rc(0.9, 'selective EM'):.3f} (τ = {THRESHOLD} was fixed in advance). Calibrating MiniCheck on human-labelled claims is the first next step.
'''
display(Markdown(text))
TAKEAWAYS = text
""")

md(r"""
## 7. Export
Writes `summary.md` and zips the whole output folder (on Colab: `MyDrive/TrustRAG/analysis/`).
""")
code(r"""
def to_markdown(frame, floatfmt='{:.3f}'):
    frame = frame.reset_index() if not isinstance(frame.index, pd.RangeIndex) else frame
    frame.columns = [' / '.join(map(str, c)) if isinstance(c, tuple) else str(c) for c in frame.columns]
    def f(v):
        return floatfmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v) else ('' if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    lines = ['| ' + ' | '.join(frame.columns) + ' |', '|' + '---|' * len(frame.columns)]
    lines += ['| ' + ' | '.join(f(v) for v in row) + ' |' for row in frame.itertuples(index=False)]
    return '\n'.join(lines)

sections = [
    f'# TrustRAG results ({EXPERIMENT_NAME})', f'Sources: {", ".join(r.name for r in ROOTS)}. Hardware: {GPU_NOTE}.',
    '## Datasets', to_markdown(SETUP), '## Router decisions', to_markdown(ROUTES),
    '## EM per dataset (abstention in parentheses)', to_markdown(SLIDE14),
    '## Main results', to_markdown(MAIN), '## Paired bootstrap (EM)',
    to_markdown(BOOT[BOOT.metric == 'EM'].pivot(index='comparison', columns='group', values='result').reindex(columns=[g for g, _ in groups])),
    '## Effect of K', to_markdown(KCURVE), '## Threshold sensitivity (K=0 replay)', to_markdown(THRESHOLDS),
    '## TrustRAG exit reasons', to_markdown(REASONS), '## TrustRAG outcomes', to_markdown(OUTCOMES),
    '## Takeaways', TAKEAWAYS]
(OUTPUT / 'summary.md').write_text('\n\n'.join(sections) + '\n', encoding='utf-8')
archive = shutil.make_archive(str(OUTPUT.parent / f'{EXPERIMENT_NAME}-analysis'), 'zip', OUTPUT)
print('Summary:', OUTPUT / 'summary.md')
print('Figures:', *sorted(p.name for p in FIGURES.glob('*.png')))
print('Tables:', *sorted(p.name for p in TABLES.glob('*.csv')))
print('ZIP:', archive)
""")


def main():
    cells = []
    for index, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"analysis-{index:02d}", "metadata": {},
                "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    notebook = {"cells": cells, "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
