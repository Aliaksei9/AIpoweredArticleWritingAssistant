"""Compare snapshot features on the whole development corpus and a later day-seven sample."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

from src.assesment_conform_of_PP_text_based import AssesmentConformPPtextBased
from src.assesment_conform_of_PP_text_based.dataset import text_group
from src.database.metric_snapshots import read_snapshot_file
from src.database.model_embedding import EmptyTextError
from src.database.time_utils import utc_datetime
from src.database.topic_detector import ArticleTopicDetector
from model_tests.social_metric_candidates import fit_shared_predictor
from src.social_metrics_prediction import ResourceInfo, SocialMetricsPredictor
from src.social_metrics_prediction.features import METRICS
from src.social_metrics_prediction.forecast_context import FORECAST_HORIZON_DAYS, closest_training_snapshots
from src.social_metrics_prediction.training import snapshot_training_targets


def archive_rows(archive, pg_restore):
    table = 'article_metric_observations'
    raw = subprocess.run([pg_restore, '--data-only', '--schema=public', '--table='+table,
                          '--file=-', str(archive)], check=True, stdout=subprocess.PIPE).stdout
    columns = None
    escapes = {'t': '\t', 'r': '\r', 'n': '\n', 'v': '\v', 'b': '\b', 'f': '\f', '\\': '\\'}
    keys = ('article_id', 'resource_id', 'source', 'text', 'published_at', 'collected_at', 'audience', *METRICS)
    for line in raw.split(b'\n'):
        line = line.rstrip(b'\r')
        if columns is None:
            prefix = f'COPY public.{table} ('.encode()
            if line.startswith(prefix) and line.endswith(b') FROM stdin;'):
                header = line[len(prefix):-len(b') FROM stdin;')].decode().split(', ')
                columns = {key: header.index(key) for key in keys}
            continue
        if line == rb'\.':
            return
        values = line.split(b'\t')
        row = {key: values[index].decode() for key, index in columns.items()}
        if any(value == r'\N' for value in row.values()):
            continue
        row['text'] = re.sub(r'\\([trnvbf\\])', lambda match: escapes[match[1]], row['text'])
        row.update({key: int(row[key]) for key in ('audience', *METRICS)})
        row['group'] = text_group(row['text'])
        yield row
    raise ValueError('Incomplete snapshot export from PostgreSQL archive')


def age_hours(row):
    return (utc_datetime(row['collected_at']) - utc_datetime(row['published_at'])).total_seconds() / 3600


def near_seven(snapshots, max_hours):
    result = {}
    for row in snapshots:
        delta = abs(age_hours(row) - FORECAST_HORIZON_DAYS * 24)
        aid = row['article_id']
        if delta <= max_hours and (aid not in result or delta < result[aid][0]):
            result[aid] = delta, row
    return {aid: row for aid, (_, row) in result.items()}


def counts_for(row):
    return [row[name] for name in METRICS]


def report(actual, old, new):
    if not len(actual):
        return None
    result = {'articles': len(actual)}
    for i, name in enumerate(METRICS):
        before = float(np.mean((actual[:, i] - old[:, i]) ** 2))
        after = float(np.mean((actual[:, i] - new[:, i]) ** 2))
        result[name] = dict(before_mse=before, after_mse=after,
                            mse_reduction_percent=100 * (1 - after / before) if before else None)
    return result


def check_archive(corpus, folds, archive, configuration, tolerance):
    forecasts = near_seven(archive, tolerance)
    vectors = corpus['features'][:, :corpus['features'].shape[1] // 2]
    ids = list(map(str, corpus['article_ids']))
    groups = corpus['groups']
    counts = corpus['counts']
    baseline, candidate = np.empty_like(counts), np.empty_like(counts)
    seen = np.zeros(len(counts), dtype=int)
    day7_actual, day7_old, day7_new = [], [], []
    replacements = []
    for part in sorted(folds.glob('fold_*/models.joblib')):
        fold = joblib.load(part)
        train, test = fold['train'], fold['test']
        seen[test] += 1
        train_groups, test_groups = set(groups[train]), set(groups[test])
        assert not train_groups & test_groups
        test_ids = {ids[i] for i in test}
        snapshot_train = [row for row in archive if row['article_id'] not in test_ids and row['group'] not in test_groups]
        fit_rows, targets, changed = snapshot_training_targets(fold['fit_rows'], counts[train],
            [ids[i] for i in train], groups[train], snapshot_train)
        replacements.append(changed)
        models = [fit_shared_predictor(rows, values, document_embeddings=vectors[train],
                  configuration=configuration, snapshots=history) for rows, values, history in
                  ((fold['fit_rows'], counts[train], None), (fit_rows, targets, snapshot_train))]
        for model, output in zip(models, (baseline, candidate)):
            output[test] = model.predict_rows(fold['test_rows'], document_embeddings=vectors[test])
        matches = [(j, i, forecasts[ids[i]]) for j, i in enumerate(test)
                   if ids[i] in forecasts and forecasts[ids[i]]['group'] == groups[i]]
        if matches:
            rows = [dict(fold['test_rows'][j], audience=snapshot['audience'],
                         horizon_days=FORECAST_HORIZON_DAYS) for j, _, snapshot in matches]
            docs = vectors[[i for _, i, _ in matches]]
            day7_actual.extend(counts_for(snapshot) for _, _, snapshot in matches)
            day7_old.extend(models[0].predict_rows(rows, document_embeddings=docs))
            day7_new.extend(models[1].predict_rows(rows, document_embeddings=docs))
        print(f'{part.parent.name}: {len(test)} checked, {len(matches)} near day 7', flush=True)
    if not np.all(seen == 1):
        raise ValueError('Expected one out-of-fold prediction for every training article')
    return (report(counts, baseline, candidate),
            report(np.asarray(day7_actual), np.asarray(day7_old), np.asarray(day7_new)), replacements)


@dataclass(frozen=True)
class FreshArticle:
    article_id: str
    group: str
    inputs: dict
    counts: list
    vector: list
    resource: ResourceInfo
    encoding_seconds: float


def prepare_fresh(rows, corpus, text_model, sources):
    if not rows:
        return []
    training_ids, training_groups = set(map(str, corpus['article_ids'])), set(corpus['groups'])
    fresh = [row for _, row in closest_training_snapshots(rows).values() if row['article_id'] not in training_ids
             and text_group(row['text']) not in training_groups and row['source'] in sources]
    if not fresh:
        return []
    encoder = text_model.encoder
    detector = ArticleTopicDetector(encoder.embedder)
    encoded = {}
    labeled = []
    for row in fresh:
        start = perf_counter()
        context = ResourceInfo(row['resource_id'], row.get('resource_name') or row['resource_id'], row['audience'], row['source'])
        body = row['text']
        if body not in encoded:
            try:
                vector = encoder.embedder.embed_document(body)
            except EmptyTextError:
                continue
            topic = detector.detect_from_embedding(vector)
            score = float(text_model.model.predict(encoder.transform([body], [topic], [vector]))[0])
            encoded[body] = vector, topic, score
        vector, topic, score = encoded[body]
        inputs = dict(topic=topic, score=score, source=context.source, resource_id=context.id,
                      audience=context.audience, published_at=row['published_at'], horizon_days=age_hours(row) / 24)
        labeled.append(FreshArticle(row['article_id'], text_group(body), inputs, counts_for(row), vector,
                                   context, perf_counter() - start))
        if len(labeled) % 500 == 0:
            print(f'Encoded {len(labeled)}/{len(fresh)} fresh articles', flush=True)
    return labeled


def fit_with_fresh(training, targets, vectors, fresh, configuration, snapshots):
    fitted_rows = [*training, *(example.inputs for example in fresh)]
    fitted_targets = np.vstack([targets, [example.counts for example in fresh]])
    fitted_vectors = np.vstack([vectors, [example.vector for example in fresh]])
    return fit_shared_predictor(fitted_rows, fitted_targets, document_embeddings=fitted_vectors,
                                       configuration=configuration, snapshots=snapshots)


def check_fresh(examples, baseline, candidate, tolerance):
    test = [example for example in examples
            if abs(example.inputs['horizon_days'] - FORECAST_HORIZON_DAYS) * 24 <= tolerance]
    if not test:
        return [], None, None, None
    results, previous, measured = [], [], []
    for article in test:
        start = perf_counter()
        row = dict(article.inputs, horizon_days=FORECAST_HORIZON_DAYS)
        for model, output in [(baseline, previous), (candidate, results)]:
            output.append(model.predict_rows([row], document_embeddings=[article.vector])[0])
        measured.append(perf_counter() - start + article.encoding_seconds)
    actual = np.asarray([a.counts for a in test])
    return (test, np.asarray(previous), report(actual, np.asarray(previous), np.asarray(results)),
            dict(mean=float(np.mean(measured)), maximum=max(measured)))


def check_fresh_folds(training, targets, vectors, fresh, weekly, previous, configuration, snapshots):
    groups = [article.group for article in fresh]
    if len(set(groups)) < 3 or not weekly:
        return None
    predictions = {}
    weekly_ids = {article.article_id for article in weekly}
    for train, valid in GroupKFold(3, shuffle=True, random_state=47).split(fresh, groups=groups):
        valid_groups = {groups[i] for i in valid}
        valid_ids = {fresh[i].article_id for i in valid}
        history = [row for row in snapshots if row['article_id'] not in valid_ids and row['group'] not in valid_groups]
        fit = fit_with_fresh(training, targets, vectors, [fresh[i] for i in train], configuration, history)
        eligible = [fresh[i] for i in valid if fresh[i].article_id in weekly_ids]
        if eligible:
            values = fit.predict_rows([dict(a.inputs, horizon_days=FORECAST_HORIZON_DAYS) for a in eligible],
                                      document_embeddings=[a.vector for a in eligible])
            predictions.update({a.article_id: prediction for a, prediction in zip(eligible, values, strict=True)})
    return report(np.asarray([a.counts for a in weekly]), previous,
                  np.asarray([predictions[a.article_id] for a in weekly]))


def run(args):
    torch.set_num_threads(4)
    corpus = joblib.load(args.corpus)
    archive = list(archive_rows(args.archive, args.pg_restore))
    baseline = SocialMetricsPredictor.load(args.baseline)
    configuration = baseline.metadata['selection']['configuration']
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        whole, archive_day7, fold_replacements = check_archive(corpus, args.folds, archive, configuration, args.tolerance)
        vectors = corpus['features'][:, :corpus['features'].shape[1] // 2]
        oof_scores, _ = joblib.load(args.scores)
        assert len(oof_scores) == len(vectors)
        training = [dict(row, score=float(score)) for row, score in zip(corpus['rows'], oof_scores, strict=True)]
        training, targets, replacements = snapshot_training_targets(
            training, corpus['counts'], corpus['article_ids'], corpus['groups'], archive)
        candidate = fit_shared_predictor(training, targets,
            document_embeddings=vectors, configuration=configuration, snapshots=archive)
        candidate.set_resources(baseline.resources)
        expected = hashlib.sha256(args.text_model.read_bytes()).hexdigest()
        assert expected == baseline.metadata['text_model_sha256']
        candidate.metadata['text_model_sha256'] = expected
        candidate.save(args.output / 'model.joblib')
        candidate = SocialMetricsPredictor.load(args.output / 'model.joblib')
        fresh = list({(row['article_id'], row['collected_at']): dict(row, group=text_group(row['text']))
                      for path in args.fresh for row in read_snapshot_file(path)}.values())
        text_model = AssesmentConformPPtextBased.load(args.text_model)
        fresh_labeled = prepare_fresh(fresh, corpus, text_model, baseline.encoder_.sources_)
        weekly, previous, live, latency = check_fresh(fresh_labeled, baseline, candidate, args.tolerance)
        extended = check_fresh_folds(training, targets, vectors, fresh_labeled, weekly, previous, configuration, [*archive, *fresh])
        history_posts = candidate.metadata['growth_history_posts']
        if fresh_labeled:
            final = fit_with_fresh(training, targets, vectors, fresh_labeled, configuration, [*archive, *fresh])
            history_posts = final.metadata['growth_history_posts']
            resources = {(r.source, r.id): r for r in baseline.resources}
            resources.update({(a.resource.source, a.resource.id): a.resource for a in fresh_labeled})
            final.set_resources(resources.values())
            final.metadata.update(text_model_sha256=expected, fresh_training_rows=len(fresh_labeled))
            final.save(args.output / 'model_with_fresh.joblib')
    report_data = dict(archive_snapshots=len(archive), growth_history_posts=candidate.metadata['growth_history_posts'],
        target_replacements=replacements, target_replacements_by_fold=fold_replacements,
        fresh_snapshots=len(fresh), fresh_resources=len({row['resource_id'] for row in fresh}),
        final_training_fresh_articles=len(fresh_labeled), final_growth_history_posts=history_posts,
        day7_tolerance_hours=args.tolerance, all_rows=whole, archive_day7=archive_day7,
        fresh_day7=live, fresh_day7_grouped_with_fresh_training=extended,
        fresh_seconds_for_both_models_and_embedding=latency)
    (args.output / 'report.json').write_text(json.dumps(report_data, indent=2), encoding='utf-8')
    print(json.dumps(report_data, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'archive', 'baseline', 'text-model', 'output', 'scores', 'folds'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--fresh', type=Path, action='append', default=[])
    parser.add_argument('--pg-restore', default='pg_restore')
    parser.add_argument('--tolerance', type=float, default=12)
    run(parser.parse_args())
