"""Train the text model from PostgreSQL or assess a local text file."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from threadpoolctl import threadpool_limits

from src.database.connection import initialize_database
from src.database.training_window import training_bounds

from .assessment import AssesmentConformPPtextBased
from .dataset import load_training_dataset
from .features import TextTopicEncoder


async def run():
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    parser = argparse.ArgumentParser(description="Train or predict popularity from text and topic")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--output", type=Path, default=Path("artifacts/text_models/standalone"))
    train.add_argument("--refresh-scores", action="store_true")
    train.add_argument("--seed", type=int, default=42)
    predict = commands.add_parser("predict")
    predict.add_argument("--model-file", type=Path, required=True)
    predict.add_argument("--text-file", type=Path, required=True)
    predict.add_argument("--topic", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.command == "predict":
            model = AssesmentConformPPtextBased.load(args.model_file)
            text = args.text_file.read_text(encoding="utf-8-sig")
            print(json.dumps(dict(model=model.model.name, topic=args.topic,
                                  score=model.assess(text, args.topic)), ensure_ascii=False))
            return
        dsn = os.getenv("DATABASE_URL")
        if not dsn:
            raise SystemExit("Set DATABASE_URL in .env")
        _, as_of = training_bounds()
        if args.refresh_scores:
            print(f"Reassessed {await initialize_database(dsn)} articles", flush=True)
        try:
            dataset = await load_training_dataset(dsn, training_as_of=as_of)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(dataset.report, ensure_ascii=False), flush=True)
        encoder = TextTopicEncoder()
        features = encoder.transform(dataset.texts, dataset.topics, dataset.embeddings)
        model = AssesmentConformPPtextBased(encoder=encoder, seed=args.seed)
        print(f"Training {model.model.name} on {len(dataset.scores)} articles", flush=True)
        model.train_features(features, dataset.scores)
        model.metadata.update(dataset_fingerprint=dataset.fingerprint, dataset=dataset.report,
                              purpose="production; fitted on all labeled rows")
        destination = args.output / f"{model.model.name}.joblib"
        model.save(destination)
        print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None) as runner:
        runner.run(run())
