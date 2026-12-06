# Colab: Plan C experiment

You only need two files:

1. `dist/TrustRAG_PlanC.ipynb`: open it in [Google Colab](https://colab.research.google.com/) and choose a GPU runtime (A100).
2. `dist/TrustRAG_PlanC_bundle.zip`: upload it to the root of Google Drive without renaming it.

Then choose "Run all". The notebook runs, in order: unpack and verify → build the environment → download models → train (or reuse) the Adaptive-RAG classifier → claim conversion check → smoke → pilot (prints measured latency and a total-time estimate) → freeze → final → ablation → pooled summary, with a results ZIP saved back to Drive. On an A100, one person running all six datasets should expect about 4–5 hours.

- The classifier is trained on the official upstream FLAN-T5-XL binary+silver data (see [ADAPTIVE_RAG.md](ADAPTIVE_RAG.md)). The checkpoint is saved to `MyDrive/TrustRAG/classifiers/` and reused after a reconnect or by other team members.
- Results are backed up every 180 seconds to `MyDrive/TrustRAG/runs/<EXPERIMENT_NAME>-all/`. After a disconnect, keep the ZIP and `EXPERIMENT_NAME` unchanged and choose "Run all" again to resume.
- To review the pilot before continuing, set `STOP_AFTER_PILOT = True` in step 1.
- To split the work across three people, set `MEMBER = 1/2/3`. The first member trains the classifier and shares `TrustRAG/classifiers`; once all three are done, merge with step 14.
- RAGAS faithfulness and human calibration of MiniCheck are optional (steps 13 and 15).

After changing the code, regenerate both files:

```powershell
.venv/Scripts/python.exe -m scripts.make_planc_notebook
```

```powershell
.venv/Scripts/python.exe -m scripts.make_colab_bundle
```

```powershell
Copy-Item TrustRAG_PlanC.ipynb dist/
```

Use a new `EXPERIMENT_NAME` after changing code or configuration so results are never mixed. Local verification does not include a GPU run; memory use and speed are confirmed by the notebook's pilot.
