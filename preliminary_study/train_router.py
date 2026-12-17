"""Step 3: train the query-complexity router on the DEV strategy results.
Label = cheapest strategy that answered the dev question correctly (Acc); if none did, the
dataset default (single-hop sets -> single_step, multi-hop sets -> multi_step)."""
import json
import pickle
from collections import Counter
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from trustrag.config import DATASETS, DEFAULT_ROUTE, MODELS_DIR, RESULTS_DIR
from trustrag.metrics import score
from trustrag.router import ORDER, ROUTER_PATH, make_router


def main():
    X, y = [], []
    for ds in DATASETS:
        for line in open(RESULTS_DIR / "dev" / f"{ds}_strategies.jsonl", encoding="utf-8"):
            r = json.loads(line)
            label = next((s for s in ORDER if score(r[s]["answer"], r["golds"])["acc"]), DEFAULT_ROUTE[ds])
            X.append(r["question"])
            y.append(label)
    print("Label distribution:", Counter(y))

    strat = y if min(Counter(y).values()) >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=strat)
    print(classification_report(yte, make_router().fit(Xtr, ytr).predict(Xte), zero_division=0))

    router = make_router().fit(X, y)                       # final model uses all dev data
    MODELS_DIR.mkdir(exist_ok=True)
    pickle.dump(router, open(ROUTER_PATH, "wb"))
    print("Saved", ROUTER_PATH)


if __name__ == "__main__":
    main()
