from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from src.assesment_conform_of_PP_metric_based import AssesmentConformPPmetricsBased
from src.assesment_conform_of_PP_text_based.dataset import load_training_dataset, text_group
from src.database.embedding_config import EMBEDDING_DIMENSIONS
from src.database.metric_snapshots import ArticleMetricSnapshotTable
from src.database.table_classes import ArticleTextTable
from src.database.training_window import snapshots_in_training_window, training_bounds
from src.social_metrics_prediction.dataset import load_metric_dataset
from src.social_metrics_prediction.training import snapshot_training_targets


AS_OF = datetime(2026, 11, 25, 12, tzinfo=timezone.utc)
START, _ = training_bounds(AS_OF)


def snapshot(article_id, published_at, observed_age=7):
    return dict(article_id=article_id, resource_id='channel', source='TG', text=article_id,
                published_at=published_at, collected_at=published_at + timedelta(days=observed_age),
                views=10000, reactions=80, comments=5, audience=100000)


class TrainingWindowTests(unittest.IsolatedAsyncioTestCase):
    def test_cutoff_uses_publication_and_rejects_future_measurements(self):
        self.assertEqual(START, AS_OF - timedelta(days=7))
        edge = snapshot('edge', START)
        eligible_early = snapshot('early', AS_OF - timedelta(hours=12), observed_age=.25)
        archived = snapshot('archived', AS_OF - timedelta(days=8), observed_age=7.25)
        just_expired = snapshot('expired', START - timedelta(microseconds=1))
        future_collection = snapshot('future', AS_OF - timedelta(days=2), observed_age=3)
        before_publication = snapshot('invalid', AS_OF - timedelta(days=2), observed_age=-1)
        self.assertEqual(snapshots_in_training_window(
            [edge, eligible_early, archived, just_expired, future_collection, before_publication], AS_OF),
            [edge, eligible_early])

    async def test_postgres_reads_use_the_same_inclusive_window(self):
        cursor = SimpleNamespace(fetchall=AsyncMock(return_value=[]))
        conn = SimpleNamespace(execute=AsyncMock(return_value=cursor))
        await ArticleTextTable(conn).list_training_data(training_as_of=AS_OF)
        await ArticleMetricSnapshotTable(conn).list(training_as_of=AS_OF)
        for call in conn.execute.await_args_list:
            query, bounds = call.args
            self.assertIn('published_at BETWEEN %s AND %s', query)
            self.assertIn('collected_at', query)
            self.assertEqual(bounds, (START, AS_OF, AS_OF))

    async def test_text_training_passes_publication_cutoff_to_database(self):
        current = dict(snapshot('current', START), topic='Технологии', embedding=None,
                       score=AssesmentConformPPmetricsBased().assess(10000, 80, 5, 100000))

        @asynccontextmanager
        async def connection():
            yield object()

        with patch('src.assesment_conform_of_PP_text_based.dataset.connect_database', AsyncMock(return_value=connection())), \
                patch('src.assesment_conform_of_PP_text_based.dataset.ArticleTextTable') as table:
            table.return_value.list_training_data = AsyncMock(return_value=[current])
            data = await load_training_dataset('unused', training_as_of=AS_OF)
        table.return_value.list_training_data.assert_awaited_once_with(training_as_of=AS_OF)
        self.assertEqual(data.article_ids, ['current'])
        self.assertEqual(data.report['training_published_since'], START.isoformat())

    async def test_valid_archived_target_recovers_a_current_row_measured_too_early(self):
        fresh = snapshot('fresh', START)
        early = snapshot('early', AS_OF - timedelta(days=1), observed_age=.5)
        rows = [snapshot('expired', START - timedelta(seconds=1)), fresh, early,
                snapshot('future', AS_OF - timedelta(days=2), observed_age=3)]

        @asynccontextmanager
        async def connection():
            yield object()

        embedder = Mock()
        embedder.embed_document.return_value = [1.] + [0.] * (EMBEDDING_DIMENSIONS - 1)
        with patch('src.social_metrics_prediction.dataset.connect_database', AsyncMock(return_value=connection())), \
                patch('src.social_metrics_prediction.dataset.ArticleTextTable') as current, \
                patch('src.social_metrics_prediction.dataset.ArticleMetricSnapshotTable') as archive, \
                patch('src.database.table_classes.ResourceTable') as catalog, \
                patch('src.database.topic_detector.ArticleTopicDetector') as detector:
            current.return_value.list_training_data = AsyncMock(return_value=[dict(fresh,
                collected_at=fresh['published_at'] + timedelta(days=1), score=0., topic='Технологии', embedding=None)])
            catalog.return_value.list_prediction_resources = AsyncMock(return_value=[])
            archive.return_value.list = AsyncMock(return_value=rows)
            detector.return_value.detect_from_embedding.return_value = 'Технологии'
            data = await load_metric_dataset('unused', training_as_of=AS_OF,
                                             encoder=SimpleNamespace(embedder=embedder))
        archive.return_value.list.assert_awaited_once_with(training_as_of=AS_OF)
        self.assertEqual(data.text.article_ids, ['fresh'])
        self.assertEqual(data.training_snapshots, [fresh, early])
        embedder.embed_document.assert_called_once_with('fresh')

    def test_target_snapshot_must_have_the_same_publication_timestamp(self):
        reading = snapshot('matching text', START + timedelta(days=1))
        current = [dict(resource_id='channel', published_at=START, horizon_days=4.)]
        counts = np.array([[4000, 40, 4]])
        fitted, targets, replaced = snapshot_training_targets(current, counts, ['matching text'],
            [text_group('matching text')], [reading])
        self.assertEqual(replaced, 0)
        self.assertEqual(fitted, current)
        np.testing.assert_array_equal(targets, counts)
