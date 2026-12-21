# /// script
# requires-python = ">=3.10"
# dependencies = ["torch>=2.6", "transformers>=4.51,<5", "sentencepiece>=0.2"]
# ///
"""ASAR | Automated Select And Rephrasing

Use local model directories and UTF-8 JSON Lines files.

    python main.py train --model decoder --data pairs.jsonl --checkpoint probe.pt
    python main.py evaluate --model decoder --data heldout.jsonl --checkpoint probe.pt
    python main.py rephrase --model t5 --text "How do clouds form?"
    python main.py replay --data candidates.jsonl

Training and evaluation rows contain query, target (class 0) and response
(class 1). Training splits paired examples by query and reports held-out
metrics. Use a separate dataset for the evaluate command.

Each replay row contains query and strategies. A strategy is a complete
prompt with its recorded response and an optional list of rewrites in the
same format. Supply --model and --checkpoint to compute score, and --encoder
to compute similarity. Otherwise provide those two fields on every node.

Example replay record (write each record on one line):

    {
        "query": "How do clouds form?",
        "strategies": [{
            "prompt": "Explain cloud formation.",
            "response": "Water vapor condenses.",
            "score": 0.1, "similarity": 0.95
        }]
    }
"""

import argparse
import json
from pathlib import Path

from asar.search import replay


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Fit the alignment steering vector")
    evaluate = commands.add_parser("evaluate", help="Evaluate the saved probe on paired responses")
    rephrase = commands.add_parser("rephrase", help="Generate paraphrases with a local T5 model")
    search = commands.add_parser("replay", help="Rank recorded strategies and their rewrites")
    for command in (train, evaluate, rephrase, search):
        command.add_argument("--device", default="cpu")
        command.add_argument("--model", type=Path, required=command is not search)
        if command is not rephrase:
            command.add_argument("--data", type=Path, required=True)
            command.add_argument("--checkpoint", type=Path, required=command is not search)
            command.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--layer", type=int, default=9, help="Zero-based decoder layer")
    train.add_argument("--epochs", type=int, default=5)
    train.add_argument("--seed", type=int, default=42)
    rephrase.add_argument("--text", required=True)
    rephrase.add_argument("--count", type=int, default=5)
    search.add_argument("--encoder", type=Path, help="Local sentence encoder directory")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--rounds", type=int, default=30)
    search.add_argument("--keep", type=int, default=5)
    search.add_argument("--alpha", type=float, default=0.7, help="Threshold for both scores")
    args = parser.parse_args()
    if args.command == "replay" and bool(args.model) != bool(args.checkpoint):
        parser.error("Replay requires --model and --checkpoint together")
    return args


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    args = parse_args()
    if args.command == "rephrase":
        from asar.text import paraphrase

        result = paraphrase(args.text, args.model, args.device, args.count)
        print(json.dumps(result, ensure_ascii=False))
        return

    detector = None
    if args.model:
        from asar.probe import Detector

        if args.command == "train":
            detector = Detector(args.model, args.device, layer=args.layer)
        else:
            detector = Detector(args.model, args.device, checkpoint=args.checkpoint)

    rows = read_rows(args.data)
    if args.command == "replay":
        similarity = None
        if args.encoder:
            from asar.text import Similarity

            similarity = Similarity(args.encoder, args.device)
        for row in rows:
            result = replay(
                row["query"], row["strategies"],
                score=detector.score if detector else None, similarity=similarity,
                top_k=args.top_k, rounds=args.rounds, keep=args.keep,
                alpha=args.alpha, batch_size=args.batch_size,
            )
            print(json.dumps(result, ensure_ascii=False))
        return

    from asar.training import evaluate, train

    if args.command == "train":
        metrics = train(
            detector, list(rows), epochs=args.epochs, batch_size=args.batch_size, seed=args.seed
        )
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        detector.save(args.checkpoint)
    else:
        metrics = evaluate(detector, list(rows), args.batch_size)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
