"""Write TrustRAG_Colab.ipynb, the single Colab entry point for the experiment.

    python -m scripts.make_colab_notebook
"""

import json
from pathlib import Path

OUTPUT = Path("TrustRAG_Colab.ipynb")
CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r"""
# TrustRAG: complete experiment (Colab)

**Upload two files**
1. This notebook: open it in [Colab](https://colab.research.google.com/) and choose a GPU runtime with **at least 20 GB** of memory (**L4 or A100**; a T4 does not fit FLAN-T5-XL with 6,000-token prompts).
2. `TrustRAG_Colab_bundle.zip`: upload it to the **root of Google Drive** without renaming it.

Then choose "Run all". The steps run in order:

| Steps | What happens | Estimated time on an A100 |
|---|---|---|
| 1–4 | Unpack and verify, build the environment, download models | 15–25 min |
| 5 | Train the Adaptive-RAG classifier (official FLAN-T5-XL binary+silver data; reuses a checkpoint already on Drive) | 15–30 min |
| 6–9 | Claim conversion check, smoke, pilot (measures per-question latency and estimates total time) | about 10 min |
| 10–11 | Freeze settings → final (50 questions per dataset × 6 systems) → ablation (30 questions, K=0/2) | about 3–4 h (one L4 with two datasets: about 2.5–5 h) |
| 12 | Summary tables, paired bootstrap, K curves; results packed to Drive | a few minutes |

Fixed settings: FLAN-T5-XL generator, MiniCheck RoBERTa-Large verifier, K=1, threshold 0.5 (fixed in advance, never tuned on final). The corpus is a reduced shared pool, so results must not be reported as an official full-corpus evaluation.

**If the runtime disconnects**: results are backed up every 180 seconds to `MyDrive/TrustRAG/runs/<experiment name>/`. Reconnect, keep the ZIP and `EXPERIMENT_NAME` unchanged, and choose "Run all" again. Finished questions are skipped and the classifier is reused from Drive.
""")

md(r"""
## 1. Settings
By default one person runs all six datasets (`MEMBER=0`). To split the work, set 1/2/3; all three members must use the same classifier checkpoint, so one member runs step 5 first and shares the `TrustRAG/classifiers` folder on Drive with the other two.
""")
code(r"""
from google.colab import drive
from pathlib import Path
import os, sys, json, subprocess, hashlib, shutil, zipfile

drive.mount('/content/drive')
ZIP_PATH = Path('/content/drive/MyDrive/TrustRAG_Colab_bundle.zip')  # change if the ZIP is elsewhere
PROJECT = Path('/content/TrustRAG')
EXPERIMENT_NAME = 'trustrag-officialcls-v1'  # keep unchanged when resuming; use a new name after code/config changes
MEMBER = 0  # 0: one person, all six datasets; 1/2/3: three-person split

RUN_CLAIM_CHECK = True     # semantic claim conversion check before the experiment (about 2 minutes)
STOP_AFTER_PILOT = False   # True: stop after the pilot for review; no freeze, no final
RUN_ABLATION = True        # K=0/2 ablation (the proposal's "varying K")

ASSIGNMENT = {0: ['squad', 'nq', 'triviaqa', 'musique', 'hotpotqa', '2wikimultihopqa'],
              1: ['squad', 'hotpotqa'], 2: ['nq', 'musique'], 3: ['triviaqa', '2wikimultihopqa']}
assert MEMBER in ASSIGNMENT, 'MEMBER must be 0, 1, 2 or 3'
assert EXPERIMENT_NAME and all(c.isalnum() or c in '-_' for c in EXPERIMENT_NAME)
MY_DATASETS = ASSIGNMENT[MEMBER]
SESSION_NAME = EXPERIMENT_NAME + (f'-member{MEMBER}' if MEMBER else '-all')
DRIVE_ROOT = Path('/content/drive/MyDrive/TrustRAG')
MIRROR = DRIVE_ROOT / 'runs' / SESSION_NAME
LOCAL_RESULTS = PROJECT / 'runs' / SESSION_NAME
assert ZIP_PATH.is_file(), f'ZIP not found; fix ZIP_PATH: {ZIP_PATH}'
print('ZIP:', ZIP_PATH, '\nDatasets in this session:', MY_DATASETS, '\nBackup:', MIRROR)
""")

md(r"""
## 2. Unpack and verify
Code and indexes live on the local `/content` disk. An existing directory is only verified, never overwritten; reset the runtime if you upload a new ZIP.
""")
code(r"""
PROJECT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(ZIP_PATH) as incoming:
    incoming_manifest = json.loads(incoming.read('BUNDLE_SHA256.json'))
existing_manifest = PROJECT / 'BUNDLE_SHA256.json'
if existing_manifest.exists():
    assert json.loads(existing_manifest.read_text()) == incoming_manifest, 'The ZIP changed: reset the runtime'
else:
    with zipfile.ZipFile(ZIP_PATH) as archive:
        root = PROJECT.resolve()
        for entry in archive.infolist():
            if not (root / entry.filename).resolve().is_relative_to(root):
                raise ValueError(f'Unsafe ZIP path: {entry.filename}')
        archive.extractall(PROJECT)

def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

manifest = json.loads((PROJECT / 'BUNDLE_SHA256.json').read_text())
bad = [name for name, expected in manifest.items()
       if not (PROJECT / name).is_file() or file_sha256(PROJECT / name) != expected]
assert not bad, f'Missing or corrupted files: {bad[:10]}'
os.chdir(PROJECT)
print(f'Verified {len(manifest)} files. Free local disk: {shutil.disk_usage(PROJECT).free / 2**30:.1f} GiB')
""")

md(r"""
## 3. Separate Python 3.11 environment
Pins PyTorch 2.6.0 (CUDA 12.4) and the model dependencies without touching Colab's own packages. All project commands below use `PYTHON`.
""")
code(r"""
def checked(command, **kwargs):
    print('>', ' '.join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True, **kwargs)

checked(['nvidia-smi'])
checked([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])
UV = [sys.executable, '-m', 'uv']
checked(UV + ['python', 'install', '3.11'])
VENV = Path('/content/trustrag-venv')
if not (VENV / 'bin/python').exists():
    checked(UV + ['venv', '--python', '3.11', str(VENV)])
PYTHON = VENV / 'bin/python'
checked(UV + ['pip', 'install', '--python', str(PYTHON), 'torch==2.6.0',
              '--index-url', 'https://download.pytorch.org/whl/cu124'])
checked(UV + ['pip', 'install', '--python', str(PYTHON), '-r', 'requirements-model.txt'])
checked([PYTHON, '-c', 'import torch; assert torch.cuda.is_available(), "CUDA unavailable: choose a GPU runtime"; '
         'print(torch.__version__, torch.cuda.get_device_name(0), '
         '"VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))'])
# FLAN-T5-XL with 6,000-token prompts runs out of memory on a 15 GB T4 (and T4 has no native bf16).
vram = float(subprocess.check_output([str(PYTHON), '-c',
    'import torch; print(torch.cuda.get_device_properties(0).total_memory / 2**30)'], text=True))
assert vram >= 20, f'GPU has {vram:.1f} GiB; choose an L4 or A100 runtime (Runtime -> Change runtime type)'
checked([PYTHON, '-m', 'unittest', 'discover', '-s', 'tests'])
""")

md(r"""
## 4. Download pinned models
FLAN-T5-XL (generator), MiniCheck RoBERTa-Large (verifier) and the spaCy sentence splitter used by IRCoT. The T5-large base for the classifier is downloaded in step 5 only if training is needed.

`spacy download` needs pip, which the uv environment does not have, so the matching `en_core_web_sm` wheel is installed with uv and loaded once as a check. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` avoids fragmentation errors: 6,000-token prompts need 3–4 GB attention buffers, which failed on a 22 GB L4 without it. It changes memory allocation only, not model outputs.
""")
code(r"""
spacy_version = subprocess.check_output([str(PYTHON), '-c', 'import spacy; print(spacy.__version__)'], text=True).strip()
model_version = '.'.join(spacy_version.split('.')[:2]) + '.0'
checked(UV + ['pip', 'install', '--python', str(PYTHON), 'en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/'
              f'en_core_web_sm-{model_version}/en_core_web_sm-{model_version}-py3-none-any.whl'])
checked([PYTHON, '-c', 'import spacy; nlp = spacy.load("en_core_web_sm"); '
         'assert [s.text for s in nlp("First sentence. Second one.").sents] == ["First sentence.", "Second one."]; print("spaCy OK")'])
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['HF_HOME'] = str(PROJECT / '.checkpoints/huggingface')
os.environ['NLTK_DATA'] = str(PROJECT / 'nltk_data')
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ.pop('HF_HUB_OFFLINE', None)  # go back online when re-running
os.environ.pop('TRANSFORMERS_OFFLINE', None)
checked([PYTHON, '-m', 'scripts.download_flan_t5', '--model', 'google/flan-t5-xl',
         '--revision', '7d6315df2c2fb742f0f5b556879d730926ca9001'])
checked([PYTHON, '-m', 'scripts.download_verifier', '--minicheck', 'roberta-large'])
""")

md(r"""
## 5. Adaptive-RAG classifier
Training data is the official upstream FLAN-T5-XL binary+silver file (3,692 rows, checked to have zero overlap with final). T5-large, learning rate 3e-5, effective batch 32, fixed at 20 epochs.

The trained checkpoint is saved to `TrustRAG/classifiers/` on Drive. After a reconnect, or when another member runs the notebook, it is reused instead of retrained.
""")
code(r"""
T5_REVISION = '150ebc2c4b72291e770f58e6057481c8d2ed331a'  # google-t5/t5-large
TRAIN_FILE = PROJECT / 'data/classifier/official-flan_t5_xl-binary_silver.json'
CLASSIFIER_NAME = 't5-large-official-flan_t5_xl-binary_silver-e20'
CLASSIFIER_DRIVE = DRIVE_ROOT / 'classifiers' / CLASSIFIER_NAME
CLASSIFIER_LOCAL = PROJECT / '.checkpoints/adaptive-classifier'  # matches configs/experiment-reduced.json

def complete(path):
    return (path / 'config.json').is_file() and (path / 'training.json').is_file()

if complete(CLASSIFIER_DRIVE):
    print('Reusing the classifier on Drive:', CLASSIFIER_DRIVE)
    if not complete(CLASSIFIER_LOCAL):
        shutil.rmtree(CLASSIFIER_LOCAL, ignore_errors=True)
        shutil.copytree(CLASSIFIER_DRIVE, CLASSIFIER_LOCAL)
else:
    assert MEMBER in (0, 1), 'In a three-person split, wait for the first member to train and share TrustRAG/classifiers'
    shutil.rmtree(CLASSIFIER_LOCAL, ignore_errors=True)  # remove a half-finished earlier attempt
    checked([PYTHON, '-m', 'scripts.train_classifier', '--train', TRAIN_FILE,
             '--output', CLASSIFIER_LOCAL, '--revision', T5_REVISION,
             '--epochs', '20', '--batch-size', '32', '--micro-batch-size', '8', '--device', 'cuda'])
    staging = CLASSIFIER_DRIVE.with_name(CLASSIFIER_NAME + '.part')
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(CLASSIFIER_LOCAL, staging)
    staging.rename(CLASSIFIER_DRIVE)
    print('Classifier saved to Drive:', CLASSIFIER_DRIVE)

checked([PYTHON, '-c',
         'import sys; from trustrag.adaptive import checkpoint_digest as d; '
         'assert d(sys.argv[1]) == d(sys.argv[2]), "Local and Drive classifiers differ"; print("classifier sha256:", d(sys.argv[1]))',
         CLASSIFIER_LOCAL, CLASSIFIER_DRIVE])
# Spot check: route distribution on pilot questions (A = no retrieval, B = single-step, C = multi-step)
checked([PYTHON, '-c', r'''
import json, collections, sys
from trustrag.adaptive import ComplexityClassifier
from trustrag.data import read_questions
router = ComplexityClassifier(sys.argv[1], "cuda")
for ds in sys.argv[2:]:
    routes = collections.Counter(router.route(q.question) for q in read_questions(f"data/experiment/{ds}-pilot.jsonl"))
    print(f"{ds:>16}", dict(routes))
''', CLASSIFIER_LOCAL, *MY_DATASETS])

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
checked([PYTHON, '-m', 'scripts.verifier_smoke', '--minicheck', 'roberta-large'])
""")

md(r"""
## 6. Restore backups and write this experiment's config
Earlier results are copied back from Drive (only files missing locally). The config comes from `configs/experiment-reduced.json`; L4 and A100 use bf16.
""")
code(r"""
checked([PYTHON, '-m', 'scripts.colab_run', '--local', LOCAL_RESULTS, '--mirror', MIRROR, '--restore-only'])
CONFIG = LOCAL_RESULTS / 'experiment-config.json'
if not CONFIG.exists():
    config = json.loads((PROJECT / 'configs/experiment-reduced.json').read_text())
    config['output_root'] = str(LOCAL_RESULTS.relative_to(PROJECT))
    config['model']['device'] = 'cuda'
    config['phases']['smoke']['systems'] = config['phases']['pilot']['systems']
    config['phases']['smoke']['k'] = [1]
    # sm_75 GPUs such as the T4 have no native BF16; T5 cannot use FP16.
    capability = subprocess.check_output([str(PYTHON), '-c',
        'import torch; print(*torch.cuda.get_device_capability(0))'], text=True).split()
    config['model']['dtype'] = 'bfloat16' if int(capability[0]) >= 8 else 'float32'
    CONFIG.write_text(json.dumps(config, indent=2) + '\n')
config = json.loads(CONFIG.read_text())
assert config['output_root'] == str(LOCAL_RESULTS.relative_to(PROJECT)), 'Config does not match the experiment directory'
assert config['adaptive']['classifier-checkpoint'] == '.checkpoints/adaptive-classifier'
assert config['model']['model'] == 'google/flan-t5-xl' and config['model']['minicheck'] == 'roberta-large'
print('dtype:', config['model']['dtype'])
MINE = ['--datasets', *MY_DATASETS]
checked([PYTHON, '-m', 'scripts.run_experiment', '--config', CONFIG, '--phase', 'smoke', *MINE])
versions = json.loads(subprocess.check_output([str(PYTHON), '-c',
    'import json, platform; from importlib.metadata import version; '
    'print(json.dumps(dict(python=platform.python_version(), **{p:version(p) for p in '
    '["torch", "transformers", "minicheck", "numpy", "datasets", "accelerate"]})))'], text=True))
version_path = LOCAL_RESULTS / 'environment.json'
if version_path.exists():
    assert json.loads(version_path.read_text()) == versions, 'Dependency versions changed: restore the environment or use a new EXPERIMENT_NAME'
else:
    version_path.write_text(json.dumps(versions, indent=2))
print('Environment:', versions)
""")

code(r"""
def mirrored(arguments):
    checked([PYTHON, '-m', 'scripts.colab_run', '--local', LOCAL_RESULTS,
             '--mirror', MIRROR, '--interval', '180', '--', PYTHON, *arguments])

def execute(phase, extra=()):
    mirrored(['-m', 'scripts.run_experiment', '--config', str(CONFIG), '--phase', phase, *extra, '--execute'])
    status = json.loads((LOCAL_RESULTS / f'{phase}-status.json').read_text())
    assert not status['failed'], status

def analyze(phase, extra=()):
    mirrored(['-m', 'scripts.analyze_experiment', '--root', str(LOCAL_RESULTS), '--phase', phase, *extra])
    report = json.loads((LOCAL_RESULTS / phase / 'analysis/report.json').read_text())
    bad = [r for r in report['summary'] if r['errors'] or r['completed'] != r['scheduled']]
    assert not bad, f'Phase not fully successful; check run.log and re-run this cell: {bad}'
    from IPython.display import display, Markdown
    display(Markdown((LOCAL_RESULTS / phase / 'analysis/tables.md').read_text()))
""")

md(r"""
## 7. Claim conversion check
Fixed semantic cases; look closely at negation, lists and comparison targets. Successful parsing does not mean the claims are semantically correct. The report is saved to `claim-conversion-xl-review.json` on Drive.
""")
code(r"""
if RUN_CLAIM_CHECK:
    mirrored(['-m', 'scripts.check_claim_conversion',
              '--model', config['model']['model'], '--revision', config['model']['model-version'],
              '--device', 'cuda', '--dtype', config['model']['dtype'],
              '--output', str(LOCAL_RESULTS / 'claim-conversion-xl-review.json')])
    review = json.loads((LOCAL_RESULTS / 'claim-conversion-xl-review.json').read_text())
    for case in review['results']:
        print('\n', case['id'], '|', case['question'], '| answer:', case['answer'])
        print('Output:', json.dumps(case['current'], ensure_ascii=False))
        print('Expected:', case['review'])
else:
    print('Skipping the claim conversion check.')
""")

md("## 8. Smoke: 1 question per dataset × 6 systems")
code(r"""
execute('smoke', MINE)
analyze('smoke')
""")

md(r"""
## 9. Pilot: 3 questions per dataset × 6 systems, with a total-time estimate
""")
code(r"""
execute('pilot', MINE)
analyze('pilot')
import csv
with open(LOCAL_RESULTS / 'pilot/analysis/summary.csv', encoding='utf-8-sig') as stream:
    rows = list(csv.DictReader(stream))
seconds = {}
for row in rows:
    print(f"{row['dataset']:>16} {row['system']:>14} coverage={float(row['coverage']):.2f} "
          f"em={float(row['em']):.2f} mean={float(row['mean_ms'])/1000:.1f}s stop={row['stop_reasons']}")
    seconds.setdefault(row['dataset'], {})[row['system']] = float(row['mean_ms']) / 1000
final_q, ablation_q = config['phases']['final']['sample'], config['phases']['ablation']['sample']
total = 0
for dataset, by in seconds.items():
    final = final_q * sum(by.values())
    verifying = by.get('trustrag', 0) + by.get('verifier-only', 0)
    ablation = ablation_q * verifying * (0.6 + 1.3) if RUN_ABLATION else 0  # K=0 about 0.6x, K=2 about 1.3x of K=1
    total += final + ablation
    print(f'{dataset}: final ≈ {final/3600:.2f} h, ablation ≈ {ablation/3600:.2f} h')
print(f'\nEstimated for this session ≈ {total/3600:.1f} h (plus 1–2 minutes of model loading per dataset)')
""")

md(r"""
## 10. Freeze settings
Records hashes of the code, config, data, classifier and question selection. Final and ablation check these hashes so different versions are never mixed.
""")
code(r"""
if STOP_AFTER_PILOT:
    raise SystemExit('STOP_AFTER_PILOT=True: review the pilot first, then set it to False and continue from step 10.')
phases = config['phases']
assert phases['final']['threshold'] == [0.5] and phases['final']['k'] == [1], phases['final']
assert phases['ablation']['k'] == [0, 2], phases['ablation']
mirrored(['-m', 'scripts.run_experiment', '--config', str(CONFIG), '--phase', 'final', '--freeze', *MINE])
frozen = json.loads((LOCAL_RESULTS / 'frozen.json').read_text())
print('Frozen. classifier sha256:', frozen.get('classifier_sha256'))
""")

md(r"""
## 11. Final, then ablation
Each configuration runs over all questions before the next, so trustrag and verifier-only come last. If the runtime disconnects, choose "Run all" again to resume.

FLAN-T5 occasionally returns empty text for a question (for example closed-book or on a very long prompt); that question is recorded as an error and excluded from the metrics. Up to `MAX_ERRORS` such errors per configuration are tolerated so the ablation still runs; more than that, or unfinished questions, stop the run as a systematic failure. Each error is listed with its message. Re-running this cell retries failed questions.
""")
code(r"""
import sqlite3
MAX_ERRORS = 2  # per configuration

def run_tolerant(phase):
    try:
        mirrored(['-m', 'scripts.run_experiment', '--config', str(CONFIG), '--phase', phase, *MINE,
                  '--execute', '--continue-on-error'])  # a failed question must not skip the next dataset
    except subprocess.CalledProcessError:
        print(f'{phase}: some questions failed; checking whether the failures are isolated.')
    mirrored(['-m', 'scripts.analyze_experiment', '--root', str(LOCAL_RESULTS), '--phase', phase])
    report = json.loads((LOCAL_RESULTS / phase / 'analysis/report.json').read_text())
    for dataset in MY_DATASETS:
        db = LOCAL_RESULTS / phase / dataset / 'results.db'
        if not db.exists():
            continue
        with sqlite3.connect(db) as con:
            runs = {rid: json.loads(m)['settings'] for rid, m in con.execute('SELECT id, manifest FROM runs')}
            for rid, qid, payload in con.execute("SELECT run_id, question_id, payload FROM results WHERE status != 'ok'"):
                print(f"  ERROR {phase}/{dataset} {runs[rid]['system']} K={runs[rid]['k']} {qid}: {str(json.loads(payload).get('error'))[:150]}")
    unfinished = [r for r in report['summary'] if r['completed'] != r['scheduled']]
    systematic = [r for r in report['summary'] if r['errors'] > MAX_ERRORS]
    assert not unfinished, f'Unfinished configurations; re-run this cell: {[(r["dataset"], r["system"], r["k"]) for r in unfinished]}'
    assert not systematic, f'More than {MAX_ERRORS} errors in {[(r["dataset"], r["system"], r["k"], r["errors"]) for r in systematic]}: check run.log'
    from IPython.display import display, Markdown
    display(Markdown((LOCAL_RESULTS / phase / 'analysis/tables.md').read_text()))

assert (LOCAL_RESULTS / 'frozen.json').is_file(), 'Run step 10 (freeze) first'
run_tolerant('final')
if RUN_ABLATION:
    run_tolerant('ablation')
print('Results directory:', MIRROR)
""")

md(r"""
## 12. Summary and export (single-person mode)
Writes system comparison tables for single-hop / multi-hop / all, paired bootstrap, K curves and threshold sensitivity, and packs the full results to Drive. In a three-person split, skip this and use step 14.
""")
code(r"""
if MEMBER == 0:
    mirrored(['-m', 'scripts.pooled_analysis', '--root', str(LOCAL_RESULTS)])
    from IPython.display import display, Markdown
    display(Markdown((LOCAL_RESULTS / 'pooled/tables.md').read_text()))
    export_path = shutil.make_archive(str(PROJECT / f'{SESSION_NAME}-results'), 'zip', LOCAL_RESULTS)
    shutil.copy2(export_path, MIRROR.parent / Path(export_path).name)
    print('Full results ZIP:', MIRROR.parent / Path(export_path).name)
else:
    print('Three-person mode: once everyone is done, one member runs step 14 to merge.')
""")

md(r"""
## 13. Optional: calibrate MiniCheck with human labels
**Copy** the claim template from `final/analysis/` on Drive to a new CSV, fill in `human_supported` (0/1), and put its path below. The project file `labels/old-pilot-claims-human.csv` holds 22 claims already labelled in an earlier pilot and can be combined with it.
""")
code(r"""
LABELS_PATH = ''  # e.g. /content/drive/MyDrive/TrustRAG/labels-final.csv
if LABELS_PATH:
    assert Path(LABELS_PATH).is_file()
    analyze('final', ['--labels', LABELS_PATH])
else:
    print('No human label file given; skipping calibration.')
""")

md(r"""
## 14. Optional: merge three members' results (one person, no GPU needed)
The other two members share their result folders on Drive with you; add shortcuts to them in My Drive, put all three folder paths (including your own `MIRROR`) in `SOURCES`, and set `RUN_MERGE = True`. Only steps 1–3 need to run first.
""")
code(r"""
SOURCES = [MIRROR]
RUN_MERGE = False
if RUN_MERGE:
    assert len(SOURCES) == 3, 'SOURCES must contain all three members\' result folders'
    freezes = [json.loads((Path(s) / 'frozen.json').read_text()) for s in SOURCES]
    def comparable(freeze):
        config = json.loads(json.dumps(freeze['config']))
        config['model'].pop('dtype', None)
        config.pop('output_root', None)
        return config, freeze['code_sha256'], freeze['workflow_sha256'], freeze['data_manifest_sha256'], freeze.get('classifier_sha256')
    assert all(comparable(f) == comparable(freezes[0]) for f in freezes), 'Frozen config, code or classifier differs between members'
    import tempfile
    MERGED = Path(tempfile.mkdtemp(prefix=f'{EXPERIMENT_NAME}-merged-', dir=PROJECT / 'runs'))
    for source in SOURCES:
        for phase in ('final', 'ablation'):
            for db in sorted((Path(source) / phase).glob('*/results.db')):
                target = MERGED / phase / db.parent.name / 'results.db'
                assert not target.exists(), f'Duplicate dataset results: {phase}/{db.parent.name}'
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(db, target)
                print('Merged', phase, db.parent.name, '<-', source)
    for phase in ('final', 'ablation'):
        checked([PYTHON, '-m', 'scripts.analyze_experiment', '--root', MERGED, '--phase', phase])
    checked([PYTHON, '-m', 'scripts.pooled_analysis', '--root', MERGED])
    out = DRIVE_ROOT / 'runs' / f'{EXPERIMENT_NAME}-merged'
    shutil.copytree(MERGED, out, dirs_exist_ok=True)
    from IPython.display import display, Markdown
    display(Markdown((MERGED / 'pooled/tables.md').read_text()))
    print('Merged results copied to Drive:', out)
else:
    print('When all three members are done, set RUN_MERGE = True.')
""")

md(r"""
## 15. Optional: RAGAS faithfulness (proposal metric)
Needs a Chat Completions service reachable from Colab as the judge; fill in its URL, model name and version. The API key is read with hidden input and never written to the notebook. Without scoring, faithfulness is empty and must not be treated as 0.
""")
code(r"""
RUN_RAGAS = False
JUDGE_BASE_URL = ''
JUDGE_MODEL = ''
JUDGE_VERSION = ''
if RUN_RAGAS:
    assert all([JUDGE_BASE_URL, JUDGE_MODEL, JUDGE_VERSION]), 'Fill in the judge service and version first'
    from getpass import getpass
    key = getpass('TRUSTRAG_JUDGE_API_KEY (press Enter if no authentication): ')
    if key:
        os.environ['TRUSTRAG_JUDGE_API_KEY'] = key
    try:
        checked(UV + ['pip', 'install', '--python', str(PYTHON), '-r', 'requirements-ragas.txt'])
        mirrored(['-m', 'scripts.score_experiment', '--root', str(LOCAL_RESULTS), '--phase', 'final',
                  '--base-url', JUDGE_BASE_URL, '--model', JUDGE_MODEL, '--model-version', JUDGE_VERSION, '--execute'])
    finally:
        os.environ.pop('TRUSTRAG_JUDGE_API_KEY', None)
        key = None
    print('After scoring, copy the judge ID from final/<dataset>/judge-result.json into the next cell.')
else:
    print('RAGAS not started.')
""")
code(r"""
JUDGE_ID = ''
if JUDGE_ID:
    analyze('final', ['--judge-id', JUDGE_ID])
""")

md(r"""
### Errors and recovery
- A phase fails: read the output and `<phase>/<dataset>/run.log`, fix the cause and re-run the same cell; finished questions are skipped and failed ones retried.
- Out of GPU memory: switch to a GPU with more memory; do not switch to a smaller model.
- Runtime recycled: reconnect to a GPU, keep the ZIP and `EXPERIMENT_NAME` unchanged, and choose "Run all".
- Final results: `final/analysis/` (per dataset) and `pooled/tables.md` (single-hop / multi-hop / all).
""")


def main():
    cells = []
    for index, (kind, text) in enumerate(CELLS):
        lines = text.splitlines(keepends=True)
        cell = {"cell_type": kind, "id": f"trustrag-{index:02d}", "metadata": {}, "source": lines}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    notebook = {"cells": cells, "metadata": {
        "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
