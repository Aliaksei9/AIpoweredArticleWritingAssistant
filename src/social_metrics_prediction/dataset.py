"""Training data from one current metric row per article."""
from dataclasses import dataclass, field
import hashlib
import json
import numpy as np

from src.database.connection import connect_database
from src.database.metric_snapshots import ArticleMetricSnapshotTable
from src.database.table_classes import ArticleTextTable
from src.database.time_utils import utc_datetime
from src.database.training_window import snapshots_in_training_window, training_bounds, training_window_report
from src.assesment_conform_of_PP_text_based.dataset import TrainingDataset, dataset_from_rows
from .features import METRICS, validate_counts
from .resources import ResourceInfo, normalize_source, prediction_resources
from .forecast_context import closest_training_snapshots, observation_horizon, validate_horizon


@dataclass
class MetricDataset:
    text: TrainingDataset
    rows: list[dict]
    counts: np.ndarray
    resources: list[ResourceInfo]
    publication_times: list[str]
    collection_times: list[str]
    horizons: list[float]
    training_snapshots: list[dict] = field(default_factory=list)

    @property
    def groups(self):
        return self.text.groups

    @property
    def scores(self):
        return self.text.scores

    @property
    def fingerprint(self):
        payload = [self.text.fingerprint, self.rows, self.counts.tolist(),
                   self.publication_times, self.collection_times, self.horizons]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def inputs(self, indices, scores):
        if len(indices) != len(scores):
            raise ValueError('Score count does not match requested rows')
        return [dict(self.rows[i], score=float(score), published_at=self.publication_times[i],
                     horizon_days=self.horizons[i]) for i, score in zip(indices, scores)]


def has_valid_observation(row):
    try:
        validate_horizon(observation_horizon(row.get('published_at'), row.get('collected_at')))
    except (TypeError, ValueError):
        return False
    return True


def metric_dataset_from_rows(rows, resources):
    ids = {str(row['article_id']) for row in rows}
    if len(ids) != len(rows):
        raise ValueError('Expected one current metric row per article ID')
    original = len(rows)
    rows = [row for row in rows if has_valid_observation(row)]
    text = dataset_from_rows(rows)
    rows_by_id = {str(row['article_id']): row for row in rows}
    accepted = [rows_by_id[article_id] for article_id in text.article_ids]
    if any(row['resource_id'] is None for row in accepted):
        raise ValueError('Training article has no resource')
    inputs = [dict(topic=row['topic'].strip(), resource_id=str(row['resource_id']),
                   source=normalize_source(row['source']), audience=int(row['audience']))
              for row in accepted]
    counts = validate_counts([[row[metric] for metric in METRICS] for row in accepted], len(accepted))

    def stamp(value):
        return value.isoformat() if hasattr(value, 'isoformat') else value

    dates = [stamp(row['published_at']) for row in accepted]
    collected = [stamp(row['collected_at']) for row in accepted]
    ages = [observation_horizon(start, end) for start, end in zip(dates, collected)]
    text.report.update(source_rows=original, excluded_time_context=original - len(rows), one_row_per_article=True)
    return MetricDataset(text, inputs, counts, resources, dates, collected, ages)


def add_snapshot_articles(rows, resources, snapshots, encoder):
    """Include eligible snapshot-only posts from the supplied training window."""
    from src.assesment_conform_of_PP_metric_based import AssesmentConformPPmetricsBased
    from src.database.embedding_config import EMBEDDING_SIGNATURE
    from src.database.model_embedding import EmptyTextError
    from src.database.topic_detector import ArticleTopicDetector

    existing = {str(row['article_id']): row for row in rows}
    usable = {article_id for article_id, row in existing.items() if has_valid_observation(row)
              and row.get('resource_id') and row.get('source') and row.get('score') is not None
              and (row.get('text') or '').strip() and (row.get('topic') or '').strip()}
    # A replacement must refer to the same publication and resource as the current row.
    eligible = []
    for snapshot in snapshots:
        article_id = str(snapshot['article_id'])
        if article_id in usable:
            continue
        current = existing.get(article_id)
        if current is not None:
            if current.get('resource_id') and str(current['resource_id']) != str(snapshot['resource_id']):
                continue
            if current.get('source') and normalize_source(current['source']) != normalize_source(snapshot['source']):
                continue
            if utc_datetime(current['published_at']) != utc_datetime(snapshot['published_at']):
                continue
        eligible.append(snapshot)
    missing = [row for _, row in closest_training_snapshots(eligible).values()]
    if not missing:
        return rows, resources
    known = {(r.source, r.id): r for r in resources}
    if encoder is None:
        from src.assesment_conform_of_PP_text_based import TextTopicEncoder
        encoder = TextTopicEncoder()
    detector = ArticleTopicDetector(encoder.embedder)
    assessor = AssesmentConformPPmetricsBased()
    recovered = {}
    for row in missing:
        score = assessor.assess(row['views'], row['reactions'], row['comments'], row['audience'])
        if score is None:
            continue
        try:
            vector = encoder.embedder.embed_document(row['text'])
        except EmptyTextError:
            continue
        topic = detector.detect_from_embedding(vector)
        recovered[str(row['article_id'])] = dict(row, score=score, topic=topic,
                                               embedding=vector, embedding_model=EMBEDDING_SIGNATURE)
        source, resource = normalize_source(row['source']), str(row['resource_id'])
        if (source, resource) not in known:
            address = row.get('post_url') or ''
            name = address.removeprefix('https://t.me/').rsplit('/', 1)[0] or resource
            known[source, resource] = ResourceInfo(resource, name, row['audience'], source)
    return [*(row for row in rows if str(row['article_id']) not in recovered), *recovered.values()], list(known.values())


async def load_metric_dataset(dsn, *, encoder=None, training_as_of=None):
    _, as_of = training_bounds(training_as_of)
    async with await connect_database(dsn) as conn:
        rows=await ArticleTextTable(conn).list_training_data(include_resource_metadata=True, training_as_of=as_of)
        resources = await prediction_resources(conn)
        snapshots = await ArticleMetricSnapshotTable(conn).list(training_as_of=as_of)
    snapshots = snapshots_in_training_window(snapshots, as_of)
    original = len(rows)
    rows, resources = add_snapshot_articles(rows, resources, snapshots, encoder)
    if not rows:
        raise ValueError('No eligible articles in the training publication window. Collect recent posts first.')
    dataset = metric_dataset_from_rows(rows, resources)
    dataset.text.report.update(training_window_report(as_of))
    dataset.training_snapshots = snapshots
    dataset.text.report.update(snapshot_only_articles=len(rows) - original, training_snapshots=len(snapshots))
    return dataset
