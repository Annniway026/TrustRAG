"""Pipeline check WITHOUT downloading any model: swaps FLAN-T5 and MiniCheck for tiny fakes and runs
every real script end to end on a few questions, writing to a temp folder. Run: python smoke_test.py"""
import sys
import tempfile
import types
from pathlib import Path

import trustrag.config as cfg

tmp = Path(tempfile.mkdtemp())
cfg.RESULTS_DIR, cfg.MODELS_DIR = tmp / "results", tmp / "models"      # keep real results untouched


class FakeGenerator:
    def run(self, prompt, max_in=1024, max_new=32):
        return "This is a fake statement about the answer." if prompt.startswith("Rewrite") else "fake"

    def answer(self, question, passages):
        return passages[0]["title"] if passages else "fake"

    def answer_direct(self, question):
        return "yes"


class FakeVerifier:
    def __init__(self, tau=0.5):
        self.tau = tau

    def prob(self, claim, passages):
        return 0.9 if passages and len(passages[0]["title"]) % 2 == 0 else 0.2


sys.modules["trustrag.generator"] = types.SimpleNamespace(Generator=FakeGenerator)
sys.modules["trustrag.verifier"] = types.SimpleNamespace(Verifier=FakeVerifier)

import run_strategies, train_router, tune_tau, run_trustrag, summarize   # noqa: E402


def run(module, *args):
    sys.argv = [module.__name__, *args]
    module.main()


run(run_strategies, "--split", "dev", "--limit", "40")
run(train_router)
run(tune_tau, "--per-dataset", "10")
run(run_strategies, "--split", "test", "--limit", "10")
run(run_trustrag, "--limit", "10")
run(summarize)
print("\nSMOKE TEST PASSED (fake models; numbers are meaningless)")
