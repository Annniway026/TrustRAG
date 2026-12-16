"""Write the standalone web-demo Colab notebook and its code bundle.

    python -m scripts.make_demo_colab

Outputs TrustRAG_Demo_Colab.ipynb (repository root) and dist/TrustRAG_Demo_bundle.zip. The demo
notebook is independent of the experiment notebook: it builds its own environment, downloads the
models, reuses the classifier saved on Drive (or trains it), precomputes the examples and starts the
web page with a public link.
"""

import json
import zipfile
from pathlib import Path

NOTEBOOK = Path("TrustRAG_Demo_Colab.ipynb")
BUNDLE = Path("dist/TrustRAG_Demo_bundle.zip")
FILES = [
    "configs/experiment.json", "configs/demo-cases.json",
    "requirements-model.txt", "requirements-demo.txt", "WEB_DEMO.md",
    "scripts/download_flan_t5.py", "scripts/download_verifier.py", "scripts/preparation.py",
    "scripts/train_classifier.py", "scripts/precompute_demo.py", "scripts/web_demo.py",
    "data/classifier/official-flan_t5_xl-binary_silver.json",
    "data/classifier/official-flan_t5_xl-binary_silver.manifest.json",
]
CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r"""
# TrustRAG web demo (Colab)

Ask a question about a Wikipedia page and compare the six systems (no retrieval, single-step, multi-step, Adaptive-RAG, TrustRAG, verifier-only) with the evaluated setup: FLAN-T5-XL, MiniCheck RoBERTa-Large and the fine-tuned Adaptive-RAG classifier. This notebook is separate from the experiment notebook and does not touch its results.

**Upload two files**
1. This notebook: open it in [Colab](https://colab.research.google.com/) on an **L4 or A100** runtime.
2. `TrustRAG_Demo_bundle.zip`: upload it to the **root of Google Drive** without renaming it.

Then choose "Run all".

| Step | What happens | Time on an L4 |
|---|---|---|
| 1–4 | Unpack, build the environment, download FLAN-T5-XL and MiniCheck | 10–15 min |
| 5 | Copy the classifier from `MyDrive/TrustRAG/classifiers/` (trains it if missing) | 1 min (training: 15–30 min) |
| 6 | Precompute the examples in `configs/demo-cases.json`; saved to `MyDrive/TrustRAG/web-demo/examples.json` | 10–20 min |
| 7 | Start the web page; open the `https://….gradio.live` link it prints | keeps running |

The examples file from step 6 can be replayed on any laptop without a GPU: `python -m scripts.web_demo --examples-only` (see `WEB_DEMO.md`).
""")

md(r"""
## 1. Settings
""")
code(r"""
from google.colab import drive
from pathlib import Path
import os, sys, json, subprocess, shutil, zipfile

drive.mount('/content/drive')
ZIP_PATH = Path('/content/drive/MyDrive/TrustRAG_Demo_bundle.zip')  # change if the ZIP is elsewhere
PROJECT = Path('/content/TrustRAG-demo')
DRIVE_ROOT = Path('/content/drive/MyDrive/TrustRAG')
CLASSIFIER_NAME = 't5-large-official-flan_t5_xl-binary_silver-e20'  # same checkpoint as the experiment
CLASSIFIER_DRIVE = DRIVE_ROOT / 'classifiers' / CLASSIFIER_NAME
DEMO_DRIVE = DRIVE_ROOT / 'web-demo'

TRAIN_CLASSIFIER_IF_MISSING = True  # False: stop if Drive has no classifier
RUN_PRECOMPUTE = True               # step 6
LAUNCH_WEB_PAGE = True              # step 7

assert ZIP_PATH.is_file(), f'ZIP not found; upload TrustRAG_Demo_bundle.zip or fix ZIP_PATH: {ZIP_PATH}'
print('ZIP:', ZIP_PATH, '\nClassifier on Drive:', CLASSIFIER_DRIVE, '\nExamples saved to:', DEMO_DRIVE)
""")

md(r"""
## 2. Unpack
Code is refreshed from the ZIP on every run; downloaded models in `.checkpoints/` are kept.
""")
code(r"""
PROJECT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(ZIP_PATH) as archive:
    root = PROJECT.resolve()
    for entry in archive.infolist():
        if not (root / entry.filename).resolve().is_relative_to(root):
            raise ValueError(f'Unsafe ZIP path: {entry.filename}')
    archive.extractall(PROJECT)
os.chdir(PROJECT)
print('Unpacked', len(zipfile.ZipFile(ZIP_PATH).namelist()), 'files into', PROJECT)
""")

md(r"""
## 3. Python 3.11 environment
Same pinned stack as the experiment (PyTorch 2.6.0 CUDA 12.4, transformers 4.45.2) plus Gradio 5.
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
checked(UV + ['pip', 'install', '--python', str(PYTHON), '-r', 'requirements-model.txt', '-r', 'requirements-demo.txt'])
vram = float(subprocess.check_output([str(PYTHON), '-c',
    'import torch; assert torch.cuda.is_available(), "CUDA unavailable: choose a GPU runtime"; '
    'print(torch.cuda.get_device_properties(0).total_memory / 2**30)'], text=True))
print(f'GPU memory: {vram:.1f} GiB')
assert vram >= 20, 'Choose an L4 or A100 runtime (Runtime -> Change runtime type); a T4 cannot hold FLAN-T5-XL with long prompts'
""")

md(r"""
## 4. Download pinned models
FLAN-T5-XL (generator), MiniCheck RoBERTa-Large (verifier) and the spaCy sentence splitter used by multi-step reasoning.
""")
code(r"""
spacy_version = subprocess.check_output([str(PYTHON), '-c', 'import spacy; print(spacy.__version__)'], text=True).strip()
model_version = '.'.join(spacy_version.split('.')[:2]) + '.0'
checked(UV + ['pip', 'install', '--python', str(PYTHON), 'en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/'
              f'en_core_web_sm-{model_version}/en_core_web_sm-{model_version}-py3-none-any.whl'])
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['HF_HOME'] = str(PROJECT / '.checkpoints/huggingface')
os.environ['NLTK_DATA'] = str(PROJECT / 'nltk_data')
os.environ.pop('HF_HUB_OFFLINE', None)
os.environ.pop('TRANSFORMERS_OFFLINE', None)
FLAN_REVISION = '7d6315df2c2fb742f0f5b556879d730926ca9001'
checked([PYTHON, '-m', 'scripts.download_flan_t5', '--model', 'google/flan-t5-xl', '--revision', FLAN_REVISION])
checked([PYTHON, '-m', 'scripts.download_verifier', '--minicheck', 'roberta-large'])
""")

md(r"""
## 5. Adaptive-RAG classifier
Reuses the checkpoint the experiment notebook saved to Drive, so the demo routes questions exactly as in the experiment. If it is missing, trains it with the same settings and saves it to Drive.
""")
code(r"""
CLASSIFIER_LOCAL = PROJECT / '.checkpoints/adaptive-classifier'

def complete(path):
    return (path / 'config.json').is_file() and (path / 'training.json').is_file()

if complete(CLASSIFIER_DRIVE):
    print('Reusing the classifier on Drive:', CLASSIFIER_DRIVE)
    if not complete(CLASSIFIER_LOCAL):
        shutil.rmtree(CLASSIFIER_LOCAL, ignore_errors=True)
        shutil.copytree(CLASSIFIER_DRIVE, CLASSIFIER_LOCAL)
elif complete(CLASSIFIER_LOCAL):
    print('Using the classifier trained earlier in this runtime:', CLASSIFIER_LOCAL)
else:
    assert TRAIN_CLASSIFIER_IF_MISSING, f'No classifier at {CLASSIFIER_DRIVE}; share it there or set TRAIN_CLASSIFIER_IF_MISSING = True'
    shutil.rmtree(CLASSIFIER_LOCAL, ignore_errors=True)
    checked([PYTHON, '-m', 'scripts.train_classifier',
             '--train', PROJECT / 'data/classifier/official-flan_t5_xl-binary_silver.json',
             '--output', CLASSIFIER_LOCAL, '--revision', '150ebc2c4b72291e770f58e6057481c8d2ed331a',
             '--epochs', '20', '--batch-size', '32', '--micro-batch-size', '8', '--device', 'cuda'])
    staging = CLASSIFIER_DRIVE.with_name(CLASSIFIER_NAME + '.part')
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(CLASSIFIER_LOCAL, staging)
    staging.rename(CLASSIFIER_DRIVE)
    print('Classifier saved to Drive:', CLASSIFIER_DRIVE)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
""")

md(r"""
## 6. Precompute the examples
Runs every question in `configs/demo-cases.json` through the six systems and prints each answer. After a disconnect, rerun: finished questions are restored from Drive and skipped. To add pages or questions, edit `configs/demo-cases.json` in the Colab file browser (it is refreshed from the ZIP on the next run, so also edit it locally).
""")
code(r"""
EXAMPLES = PROJECT / 'runs/web-demo/examples.json'
if RUN_PRECOMPUTE:
    EXAMPLES.parent.mkdir(parents=True, exist_ok=True)
    if (DEMO_DRIVE / 'examples.json').is_file() and not EXAMPLES.is_file():
        shutil.copy(DEMO_DRIVE / 'examples.json', EXAMPLES)
    checked([PYTHON, '-m', 'scripts.precompute_demo'])
    DEMO_DRIVE.mkdir(parents=True, exist_ok=True)
    shutil.copy(EXAMPLES, DEMO_DRIVE / 'examples.json')
    print('Saved to Drive:', DEMO_DRIVE / 'examples.json')
""")

md(r"""
## 7. Start the web page
Wait for `Running on public URL: https://….gradio.live` and open it in any browser (valid for 72 hours while this cell runs). The **Precomputed examples** tab replays step 6; the **Live** tab answers new questions about any Wikipedia page with FLAN-T5-XL on this GPU (about 30–90 s per question for all six systems). Stop the cell to shut the page down.
""")
code(r"""
if LAUNCH_WEB_PAGE:
    !{PYTHON} -m scripts.web_demo --backend flan-t5 --model google/flan-t5-xl --model-version {FLAN_REVISION} --share
""")


def write_notebook():
    cells = []
    for index, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"trustrag-demo-{index:02d}", "metadata": {},
                "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    notebook = {"cells": cells, "metadata": {
        "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {NOTEBOOK} ({len(cells)} cells)")


def write_bundle():
    package = Path("trustrag")
    paths = sorted(p for p in package.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    paths += [Path(name) for name in FILES]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"Missing bundle files: {missing}")
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.as_posix())
    print(f"Wrote {BUNDLE} ({len(paths)} files, {BUNDLE.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    write_notebook()
    write_bundle()
