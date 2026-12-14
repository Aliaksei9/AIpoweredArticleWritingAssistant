from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.assesment_conform_of_PP_text_based.dataset import text_group
from src.database.embedding_config import EMBEDDING_DIMENSIONS
from src.database.resources.telegram.metric_snapshots import (
    DAILY_AGES_HOURS, DAILY_TOLERANCE_HOURS, collection_windows,
)
from src.social_metrics_prediction.forecast_context import closest_training_snapshots
from src.social_metrics_prediction.growth_history import ChannelGrowthHistory
from src.social_metrics_prediction import SocialMetricsPredictor
from src.social_metrics_prediction.features import METRICS
from src.social_metrics_prediction.metric_age_curve import GROWTH_FIELDS, MetricAgeHistory, age_exposure, fit_observed_rates


class SnapshotTests(unittest.TestCase):
    def test_daily_windows_cover_a_contiguous_week(self):
        self.assertEqual(collection_windows(DAILY_AGES_HOURS, DAILY_TOLERANCE_HOURS), [(12, 180)])
        self.assertEqual(collection_windows([168, 24, 24], 6), [(18, 30), (162, 174)])

    def test_training_keeps_the_actual_age_of_the_nearest_weekly_snapshot(self):
        date = datetime(2026, 1, 1, tzinfo=timezone.utc)
        base = dict(article_id='article', published_at=date)
        same_post = [dict(base, collected_at=date + timedelta(hours=hours)) for hours in (25, 96, 164, 170, 180)]
        age, chosen = closest_training_snapshots(same_post)['article']
        self.assertEqual(chosen, same_post[2])
        self.assertAlmostEqual(age, 164 / 24)

    def test_never_uses_a_snapshot_after_publication(self):
        date = datetime(2026, 1, 1, tzinfo=timezone.utc)
        base = dict(source='TG', resource_id='channel', article_id='article', text='text',
                    reactions=0, comments=0, collected_at=date)
        later = date + timedelta(days=1)
        growth = ChannelGrowthHistory([dict(base, views=20), dict(base, views=80, collected_at=later)])
        features = growth.transform([dict(base, published_at=when) for when in (later, later + timedelta(days=1))])
        self.assertEqual(list(features[0]), [0, 0, 0, 0])
        self.assertGreater(features[1, 0], 0)


class SnapshotCliTests(unittest.IsolatedAsyncioTestCase):
    async def test_partial_collection_reports_failure(self):
        from unittest.mock import AsyncMock, patch
        from src.database.cli import run_cli

        totals = {'channels': 1, 'snapshots': 3, 'retry_after_seconds': 120, 'failed_channels': 0}
        with TemporaryDirectory() as folder, patch(
            'src.database.resources.telegram.metric_snapshots.collect_snapshots', AsyncMock(return_value=totals)
        ), self.assertRaisesRegex(SystemExit, 'Retry after 120 seconds'):
            await run_cli(['collect-snapshots', '@first', '@second', '--output', str(Path(folder) / 'snapshots.jsonl')])


class MetricAgeCurveTests(unittest.TestCase):
    def setUp(self):
        self.date = datetime(2025, 1, 1, tzinfo=timezone.utc)
        self.base = dict(source='TG', resource_id='channel', audience=1000, text='previous post',
                         article_id='previous', published_at=self.date)

    def test_intervals_split_at_stage_boundaries(self):
        self.assertEqual(age_exposure(7).tolist(), [1., 2., 4.])
        exposure = age_exposure(1.5) - age_exposure(.5)
        self.assertEqual(exposure.tolist(), [.5, .5, 0.])

    def test_channel_history_checks_time_and_exposure(self):
        earlier = dict(self.base, collected_at=self.date + timedelta(hours=12), views=100, reactions=10, comments=12)
        later = dict(self.base, collected_at=self.date + timedelta(hours=36), views=160, reactions=22, comments=8)
        after_week = dict(later, collected_at=self.date + timedelta(days=8), views=100000)
        history = MetricAgeHistory([earlier, later, after_week])
        self.assertEqual(history.pairs_by_stage.tolist(), [1, 1, 0])
        before, after = history.rates([dict(self.base, published_at=later['collected_at']),
                                      dict(self.base, published_at=self.date + timedelta(hours=37))])
        self.assertTrue(np.all(before == 0))
        self.assertTrue(np.allclose(after[0], after[1]))
        self.assertGreater(after[0, 0], 0)
        self.assertLess(after[1, 2], 0)
        self.assertTrue(np.all(after[2:] == 0))

    def test_training_estimates_rate_changes_from_multiple_totals(self):
        stages = np.array([[600., 60., 6.], [150., 15., 1.5], [50., 5., .5]])
        ages = [1., 3., 7.]
        counts = age_exposure(ages) @ stages
        fitted = fit_observed_rates(ages, counts, stages)
        np.testing.assert_allclose(fitted, stages)

    def test_model_uses_only_own_growth_and_survives_reload(self):
        earlier = dict(self.base, collected_at=self.date + timedelta(hours=12), views=50, reactions=4, comments=2)
        later = dict(self.base, collected_at=self.date + timedelta(hours=36), views=100, reactions=8, comments=4)
        rows = [dict(self.base, published_at=self.date + timedelta(days=7+i), topic='Кино', score=float(i),
                     horizon_days=float(i+2)) for i in range(6)]
        ids = [str(i) for i in range(len(rows))]
        groups = [text_group(f'post {i}') for i in range(len(rows))]
        vectors = np.eye(EMBEDDING_DIMENSIONS, dtype=np.float32)[:len(rows)]
        counts = np.asarray([[i*20+100, i*6+10, i] for i in range(len(rows))])
        configuration = {name: dict(family='ridge', alpha=10.) for name in METRICS}

        def fit(snapshots, targets):
            return SocialMetricsPredictor().fit(rows, targets, document_embeddings=vectors, groups=groups,
                article_ids=ids, configuration=configuration, snapshots=snapshots)

        model = fit([earlier, later], counts)
        new_counts = counts.copy()
        new_counts[:, 1:] *= 50
        changed = fit([earlier, dict(later, reactions=500, comments=300)], new_counts)
        expected = model.predict_rows(rows, document_embeddings=vectors)
        np.testing.assert_array_equal(expected[:, 0], changed.predict_rows(rows, document_embeddings=vectors)[:, 0])
        self.assertEqual(tuple(model.shared_input_fields[-3:]), GROWTH_FIELDS)
        self.assertTrue(all(head.growth_scaler.n_features_in_ == 3 for head in model.estimators_))
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'model.joblib'
            model.save(path)
            loaded = SocialMetricsPredictor.load(path)
            np.testing.assert_array_equal(expected, loaded.predict_rows(rows, document_embeddings=vectors))

        # Each phase duration contributes to the total at the requested age.
        same_post = [dict(rows[0], horizon_days=age) for age in (2., 3., 7.)]
        predictions = model.predict_rows(same_post, document_embeddings=np.repeat(vectors[:1], len(same_post), axis=0))
        self.assertTrue(np.all(np.diff(predictions, axis=0) >= 0))
        with self.assertRaises(ValueError):
            model.predict_rows([dict(rows[0], horizon_days=8.)], document_embeddings=vectors[:1])
