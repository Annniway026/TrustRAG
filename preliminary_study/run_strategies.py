"""Step 2 / 5: run no-retrieval, single-step and multi-step on every question of a split.
Results are appended to results/<split>/<dataset>_strategies.jsonl (safe to stop and resume)."""
import argparse
import json
from tqdm import tqdm
from trustrag.config import DATASETS, RESULTS_DIR
from trustrag.data import load_split
from trustrag.retriever import BM25Retriever
from trustrag.strategies import STRATEGIES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--limit", type=int, default=None, help="only first N questions (for quick tests)")
    args = ap.parse_args()

    from trustrag.generator import Generator
    gen = Generator()

    for ds in args.datasets:
        out = RESULTS_DIR / args.split / f"{ds}_strategies.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
        retriever = BM25Retriever(ds)
        with open(out, "a", encoding="utf-8") as f:
            for ex in tqdm(load_split(ds, args.split)[:args.limit], desc=f"{args.split}/{ds}"):
                if ex["id"] in done:
                    continue
                rec = {k: ex[k] for k in ("id", "dataset", "question", "golds")}
                for name, fn in STRATEGIES.items():
                    r = fn(ex["question"], retriever, gen)
                    r["passage_ids"] = [p["id"] for p in r.pop("passages")]
                    rec[name] = r
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
