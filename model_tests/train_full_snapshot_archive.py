"""Verify and train the age-curve bundle on all eligible archived Telegram posts."""

import argparse
from collections import defaultdict
from datetime import timedelta
import json
from pathlib import Path
import subprocess
from time import perf_counter

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

from src.assesment_conform_of_PP_metric_based import AssesmentConformPPmetricsBased
from src.assesment_conform_of_PP_text_based.dataset import text_group
from src.assesment_conform_of_PP_text_based.features import TextTopicEncoder
from src.assesment_conform_of_PP_text_based.neural_network import training_device
from src.database.model_embedding import EmptyTextError
from src.database.time_utils import utc_datetime
from src.database.topic_detector import ArticleTopicDetector
from src.social_metrics_prediction import ResourceInfo, SocialMetricsPredictor
from src.social_metrics_prediction.features import METRICS
from src.social_metrics_prediction.forecast_context import (
    FORECAST_HORIZON_DAYS, MIN_HORIZON_DAYS, closest_training_snapshots,
)
from src.social_metrics_prediction.model_pair import load_paired_text, save_model_pair
from src.social_metrics_prediction.training import cross_fitted_scores, train_text_head


def read_postgres(query, database):
    result = subprocess.run(
        ["docker", "compose", "exec", "-T", "db", "psql", "-XqAt", "-v", "ON_ERROR_STOP=1",
         "-U", "coursework", "-d", database, "-c", query],
        capture_output=True, encoding="utf-8", check=True,
    )
    return [json.loads(line) for line in result.stdout.split("\n") if line.strip()]


def make_features(pairs, encoder):
    texts = list(dict.fromkeys(row["text"] for _, row in pairs))
    detector = ArticleTopicDetector(encoder.embedder)
    prepared = {}
    for start in range(0, len(texts), 96):
        batch = texts[start:start + 96]
        try:
            vectors = encoder.embedder.embed_documents(batch)
        except EmptyTextError:
            vectors = []
            for text in batch:
                try:
                    vectors.append(encoder.embedder.embed_document(text))
                except EmptyTextError:
                    vectors.append(None)
        for text, vector in zip(batch, vectors, strict=True):
            if vector is not None:
                prepared[text] = detector.detect_from_embedding(vector), vector
        if start % 960 == 0:
            print(f"Encoded {min(start + len(batch), len(texts))}/{len(texts)} texts", flush=True)
    return prepared


def corpus(pairs, prepared, encoder):
    assessor = AssesmentConformPPmetricsBased()
    rows, counts, ids, groups, documents, topics, vectors, labels = [], [], [], [], [], [], [], []
    for age, row in pairs:
        text = row["text"]
        if text not in prepared:
            continue
        topic, vector = prepared[text]
        metric_values = [row[metric] for metric in METRICS]
        score = assessor.assess(*metric_values, row["audience"])
        if score is None:
            continue
        rows.append(dict(topic=topic, audience=row["audience"], source=row["source"],
                         resource_id=row["resource_id"], published_at=row["published_at"], horizon_days=age))
        counts.append(metric_values)
        ids.append(row["article_id"])
        groups.append(row["group"])
        documents.append(text)
        topics.append(topic)
        vectors.append(vector)
        labels.append(score)
    features = encoder.transform(documents, topics, vectors)
    return dict(rows=rows, counts=np.asarray(counts), ids=np.asarray(ids), groups=np.asarray(groups),
                features=features, vectors=features[:, :features.shape[1]//2], labels=np.asarray(labels))


def forecast_rows(data, indices, scores):
    return [dict(data["rows"][i], score=float(score)) for i, score in zip(indices, scores, strict=True)]


def fit_social(data, indices, history, config, threads):
    scores, _ = cross_fitted_scores(
        data["features"][indices], data["labels"][indices], data["groups"][indices],
        threads=threads, on_progress=lambda message: print(message, flush=True),
    )
    return SocialMetricsPredictor().fit(
        forecast_rows(data, indices, scores), data["counts"][indices],
        document_embeddings=data["vectors"][indices], groups=data["groups"][indices],
        snapshots=history, article_ids=data["ids"][indices], configuration=config,
    )


def channel_key(row):
    return row["source"], row["resource_id"]


def channel_mean(train, indices, test_rows):
    by_channel = defaultdict(list)
    for i in indices:
        by_channel[channel_key(train["rows"][i])].append(train["counts"][i])
    global_mean = np.mean([value for values in by_channel.values() for value in values], axis=0)
    channel_means = {key: np.mean(values, axis=0) for key, values in by_channel.items()}
    return np.asarray([channel_means.get(channel_key(row), global_mean) for row in test_rows])


def summarize(data, indices, results, baseline):
    actual = data["counts"][indices]
    mse_model, mse_mean = (np.square(prediction - actual).mean(axis=0) for prediction in (results, baseline))
    return dict(posts=len(indices), channels=len({channel_key(data["rows"][i]) for i in indices}),
                metrics={name: dict(model_mse=float(mse_model[i]), mean_mse=float(mse_mean[i]),
                    improvement_pct=float(100 * (1 - mse_model[i] / mse_mean[i])) if mse_mean[i] else None)
                    for i, name in enumerate(METRICS)})


def summarize_observed_ages(data, indices, predictions, baseline):
    report = summarize(data, indices, predictions, baseline)
    ages = np.asarray([data["rows"][i]["horizon_days"] for i in indices])
    age_ranges = [
        ("2–<3", (MIN_HORIZON_DAYS <= ages) & (ages < 3)),
        ("3–<5", (3 <= ages) & (ages < 5)),
        ("5–7", (5 <= ages) & (ages <= FORECAST_HORIZON_DAYS)),
    ]
    report["by_age_days"] = {
        label: summarize(data, indices[mask], predictions[mask], baseline[mask])
        for label, mask in age_ranges if mask.any()
    }
    return report


def run_validation(data, archive, config, encoder, threads):
    n = len(data["rows"])
    actual_predictions = np.full((n, 3), np.nan)
    actual_means = actual_predictions.copy()
    text_predictions = np.full(n, np.nan)
    splitter = GroupKFold(n_splits=3, shuffle=True, random_state=42)
    for fold, (train, test) in enumerate(splitter.split(data["features"], groups=data["groups"]), 1):
        print(f"Validation fold {fold}/3: {len(train)} train, {len(test)} held out", flush=True)
        blocked_groups, blocked_ids = set(data["groups"][test]), set(data["ids"][test])
        history = [row for row in archive if row["group"] not in blocked_groups and row["article_id"] not in blocked_ids]
        social = fit_social(data, train, history, config, threads)
        upstream = train_text_head(encoder, data["features"][train], data["labels"][train],
                                   threads=threads)
        text_predictions[test] = upstream.model.predict(data["features"][test])
        rows = forecast_rows(data, test, text_predictions[test])
        actual_predictions[test] = social.predict_rows(rows, document_embeddings=data["vectors"][test])
        actual_means[test] = channel_mean(data, train, rows)
    return dict(
        grouped_cv_at_observed_age=summarize_observed_ages(data, np.arange(n), actual_predictions, actual_means),
        text_rmse=float(np.sqrt(np.square(text_predictions - data["labels"]).mean())),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--database", default="velesai_experiment")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prepared", type=Path, help="Reuse the same frozen archive and document features")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = training_device()
    started = perf_counter()
    print(f"PyTorch {torch.__version__}, training on {device}", flush=True)
    if args.prepare_only and args.prepared is None:
        parser.error("--prepare-only requires --prepared")
    if args.prepared is not None and args.prepared.is_file():
        prepared_run = joblib.load(args.prepared)
    else:
        prepared_run = prepare_archive(args)
        if args.prepared is not None:
            joblib.dump(prepared_run, args.prepared, compress=1)
    if args.prepare_only:
        return
    if len(prepared_run) in (7, 8):
        # Older prepared files also stored the inputs of a second validation.
        archive_summary, snapshots, _, _, encoder, data = prepared_run[:6]
    else:
        archive_summary, snapshots, encoder, data = prepared_run
    config = SocialMetricsPredictor.load(args.reference).metadata["selection"]["configuration"]
    with threadpool_limits(limits=args.threads):
        report = run_validation(data, snapshots, config, encoder, args.threads)
        report.update(archive_readings=archive_summary["archive_readings"], usable_age_readings=len(snapshots),
                      torch_version=torch.__version__, device=str(device),
                      gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        evaluation = args.output_dir / "evaluation.json"
        evaluation.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        print(f"Final fit on all {len(data['rows'])} eligible articles", flush=True)
        indices = np.arange(len(data["rows"]))
        social = fit_social(data, indices, snapshots, config, args.threads)
        text = train_text_head(encoder, data["features"], data["labels"], threads=args.threads)
        devices = [component.training_device_ for component in text.model.components_]
        if devices != [str(device)] * len(devices):
            raise RuntimeError(f"Text ensemble did not train on {device}: {devices}")
        names = {row["id"]: row["name"] for row in read_postgres(
            "SELECT row_to_json(r) FROM resource r", args.database)}
        resources = {}
        for row in sorted(snapshots, key=lambda row: utc_datetime(row["collected_at"])):
            url = row.get("post_url") or ""
            handle = url.removeprefix("https://t.me/").rsplit("/", 1)[0]
            key = channel_key(row)
            name = names.get(row["resource_id"]) or handle or (resources[key].name if key in resources else row["resource_id"])
            resources[key] = ResourceInfo(row["resource_id"], name, row["audience"], row["source"])
        social.set_resources(resources.values())
        social.metadata.update(dataset=dict(training_scope="full_archive", **archive_summary,
            eligible_readings=len(snapshots), training_rows=len(indices)),
            crossfit_folds=3, text_strategy="additive_ensemble", training_device=str(device), evaluation="evaluation.json")
        text.metadata.update(training_device=str(device), component_training_devices=devices)
        target = args.output_dir / "model_age_curves.joblib"
        save_model_pair(social, text, destination=target,
                        text_export=args.output_dir / "neural_network.joblib")
        loaded = SocialMetricsPredictor.load(target)
        upstream = load_paired_text(loaded)
        predicted = loaded.predict_rows(forecast_rows(data, [0], upstream.model.predict(data["features"][:1])),
                                        document_embeddings=data["vectors"][:1])
        assert predicted.shape == (1, 3) and np.isfinite(predicted).all() and np.all(predicted >= 0)
    print(f"Saved and verified {target} after {perf_counter()-started:.1f}s", flush=True)


def prepare_archive(args, *, as_of=None):
    records = read_postgres("SELECT row_to_json(s) FROM article_metric_snapshots s ORDER BY article_id,collected_at",
                            args.database)
    if as_of is not None:
        records = [row for row in records if utc_datetime(row["collected_at"]) <= as_of]
    snapshots = []
    for row in records:
        captured, published = utc_datetime(row["collected_at"]), utc_datetime(row["published_at"])
        if timedelta(0) < captured - published <= timedelta(days=FORECAST_HORIZON_DAYS) and row["text"].strip():
            snapshots.append(dict(row, group=text_group(row["text"])))
    pairs = list(closest_training_snapshots(snapshots).values())
    if not pairs:
        raise ValueError("The archive contains no eligible article observations")
    print(f"Archive: {len(records)} readings, {len(snapshots)} within seven days, {len(pairs)} candidate articles",
          flush=True)
    encoder = TextTopicEncoder()
    print(f"E5 device: {encoder.embedder.model.device}", flush=True)
    prepared = make_features(pairs, encoder)
    data = corpus(pairs, prepared, encoder)
    summary = dict(archive_readings=len(records), training_as_of=max(
        utc_datetime(row["collected_at"]) for row in records).isoformat())
    return summary, snapshots, encoder, data


if __name__ == "__main__":
    main()
