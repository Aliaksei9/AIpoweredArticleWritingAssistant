"""Train the selected family or predict counts for a topic and resource."""

import argparse
import asyncio
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from dotenv import load_dotenv
from threadpoolctl import threadpool_limits

from src.database.connection import initialize_database
from src.model_artifacts import write_artifact
from src.assesment_conform_of_PP_text_based import TextTopicEncoder

from .dataset import load_metric_dataset
from .model_pair import load_paired_text, save_model_pair
from .predictor import SocialMetricsPredictor
from .resources import database_resources, merge_resource_catalog
from .features import METRICS
from .forecast_context import forecast_context
from .training import cross_fitted_scores, snapshot_training_targets, train_text_head


def progress(message):
    print(message, flush=True)


@contextmanager
def compute_threads(count):
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(count)
        with threadpool_limits(limits=count):
            yield
    finally:
        torch.set_num_threads(previous)


async def run():
    root = Path(__file__).resolve().parents[2]
    load_dotenv(root / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--output", type=Path, default=Path("artifacts/social_metrics/model.joblib"))
    train.add_argument("--text-model-file", type=Path, help="Also export the standalone text model to this file")
    train.add_argument("--folds", type=int, default=3)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--threads", type=int, default=4)
    predict = commands.add_parser("predict")
    predict.add_argument("--model-file", type=Path, default=Path("artifacts/social_metrics/model.joblib"))
    predict.add_argument("--topic", required=True)
    predict.add_argument("--resource", required=True, help="Resource UUID or exact database name")
    predict.add_argument("--source", default="TG")
    predict.add_argument("--offline-resources", action="store_true", help="Use audience snapshot from model artifact")
    predict.add_argument('--published-at',help='Planned publication timestamp with timezone')
    predict.add_argument("--text-file", type=Path, required=True)
    commands.add_parser("resources")
    args = parser.parse_args()
    dsn = os.getenv("DATABASE_URL")
    offline = args.command == "predict" and args.offline_resources
    if not dsn and not offline:
        parser.error("Set DATABASE_URL in .env")
    if args.command == "resources":
        resources = await database_resources(dsn)
        print(json.dumps([asdict(r) for r in resources], ensure_ascii=False, indent=2))
    elif args.command == "predict":
        try:
            await predict_counts(args, dsn)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    else:
        await train_models(args, dsn, parser)


async def predict_counts(args, dsn):
    social_model = SocialMetricsPredictor.load(args.model_file)
    if not args.offline_resources:
        current_resources = await database_resources(dsn)
        catalog = merge_resource_catalog(current_resources, social_model.resources)
        social_model.set_resources(catalog)
    text_model = load_paired_text(social_model)
    body = args.text_file.read_text(encoding="utf-8-sig")
    context = forecast_context(args.published_at)
    with compute_threads(4):
        vector = text_model.encoder.embedder.embed_document(body)
        features = text_model.encoder.transform([body], [args.topic], [vector])
        score = float(text_model.model.predict(features)[0])
        prediction = social_model.predict(args.topic, score, args.resource, args.source,
                                          document_embedding=vector, published_at=context["published_at"])
    print(json.dumps(dict(topic=args.topic, resource=args.resource, source=args.source,
                          popularity_score=score, forecast=dict(context, horizon_modelled=True,
                          horizon_sensitive_metrics=list(METRICS)), **prediction.to_dict()), ensure_ascii=False))


async def train_models(args, dsn, parser):
    if args.folds < 2 or args.threads < 1:
        parser.error("At least two folds and positive threads required")
    manifest_path = args.output.with_suffix(".training.json")
    if args.text_model_file is not None and args.text_model_file.resolve() in {args.output.resolve(), manifest_path.resolve()}:
        parser.error("The bundle, text export and training report require distinct paths")
    await initialize_database(dsn, recalculate_scores=False)
    encoder = TextTopicEncoder()
    with compute_threads(args.threads):
        try:
            dataset = await load_metric_dataset(dsn, encoder=encoder)
        except ValueError as error:
            parser.error(str(error))
        snapshots = dataset.training_snapshots
        if len(set(dataset.groups)) < args.folds:
            parser.error(f'The training window needs at least {args.folds} distinct texts for cross-fitting')
        progress(f"Training on {len(dataset.scores)} articles / {len(dataset.resources)} resources")
        features = encoder.transform(dataset.text.texts, dataset.text.topics, dataset.text.embeddings)
        scores, audit = cross_fitted_scores(features, dataset.scores, dataset.groups,
            folds=args.folds, seed=args.seed, threads=args.threads, on_progress=progress)
        inputs = dataset.inputs(np.arange(len(scores)), scores)
        inputs, targets, replacements = snapshot_training_targets(
            inputs, dataset.counts, dataset.text.article_ids, dataset.groups, snapshots)
        progress(f'Using a more suitable recorded age for {replacements} social metric targets')
        model = SocialMetricsPredictor().fit(
            inputs, targets, document_embeddings=features[:, :features.shape[1] // 2],
            groups=dataset.groups, snapshots=snapshots, article_ids=dataset.text.article_ids)
        model.set_resources(dataset.resources)
        progress("Training the final text neural network on all rows")
        text_model = train_text_head(encoder, features, dataset.scores, seed=args.seed, threads=args.threads)
        text_model.metadata.update(dataset=dataset.text.report,
            dataset_fingerprint=dataset.text.fingerprint, purpose="production; all labeled rows")
        model.metadata.update(dataset=dataset.text.report, dataset_fingerprint=dataset.fingerprint,
            crossfit_folds=args.folds, purpose="production; all labeled rows",
            text_strategy=text_model.model.strategy, text_training_rows=len(dataset.scores))
        save_model_pair(model, text_model, destination=args.output, text_export=args.text_model_file)
        manifest = dict(dataset_fingerprint=dataset.fingerprint, metadata=model.metadata,
            text_model=str(args.text_model_file.resolve()) if args.text_model_file else None,
            text_model_embedded=True, social_model=str(args.output.resolve()),
            social_model_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
            article_ids=dataset.text.article_ids, crossfit=audit, out_of_fold_scores=scores.tolist())
        write_artifact(manifest_path, lambda path: path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"))
        progress(f"Saved model pair to {args.output}")
        if args.text_model_file is not None:
            progress(f"Exported text model to {args.text_model_file}")


if __name__ == "__main__":
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None) as runner:
        runner.run(run())
