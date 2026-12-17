"""Step 7: turn results/test/*_final.jsonl into the tables for the report."""
import json
import pandas as pd
from trustrag.config import RESULTS_DIR
from trustrag.metrics import score


def main():
    rows = []
    for path in sorted((RESULTS_DIR / "test").glob("*_final.jsonl")):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            for name, s in r["systems"].items():
                rows.append({"dataset": r["dataset"], "system": name, "abstained": int(s["abstained"]),
                             "support": s["support"], "retrieval": s["retrieval_steps"],
                             "llm_calls": s["llm_calls"], "latency": s["latency"],
                             **score(s["answer"], r["golds"])})
    df = pd.DataFrame(rows)

    per = df.groupby(["dataset", "system"]).agg(
        EM=("em", "mean"), F1=("f1", "mean"), Acc=("acc", "mean"), abstain_rate=("abstained", "mean"),
        support=("support", "mean"), retrieval=("retrieval", "mean"),
        llm_calls=("llm_calls", "mean"), latency=("latency", "mean")).reset_index()
    answered = df[df.abstained == 0].groupby(["dataset", "system"]).agg(
        Acc_answered=("acc", "mean"), F1_answered=("f1", "mean")).reset_index()
    per = per.merge(answered, on=["dataset", "system"], how="left")
    base = per[per.system == "single_step"].set_index("dataset")["latency"]
    per["latency_vs_single"] = per["latency"] / per["dataset"].map(base)

    macro = per.drop(columns="dataset").groupby("system").mean(numeric_only=True)   # macro-avg over datasets
    order = ["no_retrieval", "single_step", "multi_step", "adaptive_rag"] + \
            [f"{p}_K{k}" for p in ("trustrag", "verifier_only") for k in range(4)]
    macro = macro.reindex([s for s in order if s in macro.index])

    per.to_csv(RESULTS_DIR / "summary_per_dataset.csv", index=False)
    macro.to_csv(RESULTS_DIR / "summary_macro.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("MACRO AVERAGE OVER DATASETS\n", macro.round(3).to_string())
    for ds, g in per.groupby("dataset"):
        print(f"\n{ds}\n", g.drop(columns="dataset").set_index("system").round(3).to_string())


if __name__ == "__main__":
    main()
