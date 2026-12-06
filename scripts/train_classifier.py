"""Train question -> A/B/C T5 with the upstream LR, batch size, optimizer and linear schedule."""

import argparse
import json
import random
from pathlib import Path

from scripts.preparation import sha256


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, default=Path("data/classifier/train.json"))
    cli.add_argument("--output", type=Path, default=Path(".checkpoints/adaptive-classifier"))
    cli.add_argument("--model", default="google-t5/t5-large")
    cli.add_argument("--revision", required=True, help="Pin the base checkpoint revision")
    cli.add_argument("--epochs", type=int, default=20, help="Fix before final evaluation; upstream sweeps 15/20/25/30/35")
    cli.add_argument("--batch-size", type=int, default=32)
    cli.add_argument("--micro-batch-size", type=int, default=1)
    cli.add_argument("--learning-rate", type=float, default=3e-5)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = cli.parse_args()
    if min(args.epochs, args.batch_size, args.micro_batch_size) <= 0 or args.learning_rate <= 0:
        cli.error("Epochs, batch sizes and learning rate must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Output is not empty; use a fresh classifier directory")
    rows = json.loads(args.train.read_text(encoding="utf-8"))
    if not rows or any(r.get("answer") not in ("A", "B", "C") or not r.get("question", "").strip() for r in rows):
        cli.error("Train file must contain nonempty questions with A/B/C labels")
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, revision=args.revision).to(device)
    if model.config.model_type != "t5":
        cli.error("Use a T5 encoder-decoder classifier")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    steps = args.epochs * ((len(rows) + args.batch_size - 1) // args.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, steps)
    for epoch in range(args.epochs):
        random.shuffle(rows)
        total_loss = 0.0
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            optimizer.zero_grad()
            for offset in range(0, len(batch), args.micro_batch_size):
                micro = batch[offset:offset + args.micro_batch_size]
                inputs = tokenizer([r["question"].strip() for r in micro], padding=True,
                                   truncation=True, max_length=384, return_tensors="pt").to(device)
                targets = tokenizer(text_target=[r["answer"] for r in micro], padding=True, return_tensors="pt")["input_ids"].to(device)
                targets[targets == tokenizer.pad_token_id] = -100
                loss = model(**inputs, labels=targets).loss * len(micro) / len(batch)
                loss.backward()
                total_loss += loss.item()
            optimizer.step()
            scheduler.step()
        print(json.dumps({"epoch": epoch + 1, "loss_sum": total_loss}), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    metadata = vars(args) | {"train_sha256": sha256(args.train), "input": "raw question", "labels": ["A", "B", "C"],
                             "max_input_tokens": 384, "optimizer": "AdamW", "schedule": "linear-no-warmup"}
    args.output.joinpath("training.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
