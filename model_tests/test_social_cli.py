import io
import json
import os
import unittest
from contextlib import asynccontextmanager, chdir, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from model_tests.test_text_assessment import FakeEmbedder
from src.assesment_conform_of_PP_metric_based import AssesmentConformPPmetricsBased
from src.social_metrics_prediction.__main__ import run
from src.social_metrics_prediction import SocialMetricsPredictor


class SocialCommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_train_with_snapshots_then_predict_from_the_bundle(self):
        published = datetime.now(timezone.utc) - timedelta(days=6)
        assessor = AssesmentConformPPmetricsBased()
        rows = [
            dict(article_id=str(i), text=f"article {i}", topic="Игры", resource_id="channel",
                 source="TG", audience=1000, views=100+i, reactions=3, comments=1,
                 published_at=published, collected_at=published + timedelta(days=3),
                 score=assessor.assess(100+i, 3, 1, 1000), embedding=None)
            for i in range(6)
        ]
        snapshots = [dict(rows[0], collected_at=published + timedelta(days=5), views=150)]
        catalog = [dict(id="channel", name="Канал", reader_count=1000, source="TG")]

        @asynccontextmanager
        async def connection():
            yield object()

        with (
            TemporaryDirectory() as directory, chdir(directory),
            patch.dict(os.environ, {"DATABASE_URL": "test", "VELESAI_TORCH_DEVICE": "cpu"}),
            patch("src.social_metrics_prediction.__main__.initialize_database", new_callable=AsyncMock),
            patch("src.social_metrics_prediction.dataset.connect_database", AsyncMock(return_value=connection())),
            patch("src.database.table_classes.ArticleTextTable.list_training_data", AsyncMock(return_value=rows)),
            patch("src.database.table_classes.ResourceTable.list_prediction_resources", AsyncMock(return_value=catalog)),
            patch("src.database.metric_snapshots.ArticleMetricSnapshotTable.list", AsyncMock(return_value=snapshots)) as archive,
            patch("src.assesment_conform_of_PP_text_based.features.TextEmbedder", return_value=FakeEmbedder()),
        ):
            with patch("sys.argv", ["social", "train", "--folds", "2", "--threads", "1"]), redirect_stdout(io.StringIO()):
                await run()
            archive.assert_awaited_once()
            bundle = Path("artifacts/social_metrics/model.joblib")
            model = SocialMetricsPredictor.load(bundle)
            self.assertEqual(model.metadata["target_horizon_range_days"], [3., 5.])
            self.assertEqual(model.metadata["dataset"]["training_snapshots"], 1)
            self.assertTrue(bundle.with_suffix(".training.json").is_file())
            Path("article.txt").write_text("article 7", encoding="utf-8")
            output = io.StringIO()
            with patch("sys.argv", ["social", "predict", "--offline-resources", "--topic", "Игры",
                                    "--resource", "Канал", "--text-file", "article.txt"]), redirect_stdout(output):
                await run()
            prediction = json.loads(output.getvalue())
            self.assertEqual(prediction["forecast"]["horizon_days"], 7)
            self.assertTrue(-10 <= prediction["popularity_score"] <= 10)
            for metric in ("views", "reactions", "comments"):
                self.assertIsInstance(prediction[metric], int)
                self.assertGreaterEqual(prediction[metric], 0)
