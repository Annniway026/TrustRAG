import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed_data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

DATASETS = ["squad", "nq", "trivia", "musique", "hotpotqa", "2wikimultihopqa"]

# Fallback route when no strategy answers a dev question correctly
# (dataset "inductive bias": single-hop sets -> single, multi-hop sets -> multi).
DEFAULT_ROUTE = {
    "squad": "single_step", "nq": "single_step", "trivia": "single_step",
    "musique": "multi_step", "hotpotqa": "multi_step", "2wikimultihopqa": "multi_step",
}

GENERATOR_MODEL = "google/flan-t5-large"
MAX_CTX = 5            # passages given to the generator / verifier
PASSAGE_WORDS = 100    # each passage is cut to its first 100 words in prompts
MAX_K = 3              # max correction rounds (K = 0..3 are all reported)


def load_tau(default=0.5):
    path = MODELS_DIR / "tau.json"
    return json.load(open(path))["tau"] if path.exists() else default
