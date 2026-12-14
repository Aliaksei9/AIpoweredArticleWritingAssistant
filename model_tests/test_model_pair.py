import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from src.database.embedding_config import EMBEDDING_DIMENSIONS

from src.social_metrics_prediction import SocialMetricsPredictor
from src.social_metrics_prediction.model_pair import load_paired_text, save_model_pair


class ModelPairTests(unittest.TestCase):
    def test_publication_failure_preserves_last_pair_and_export(self):
        rows = [dict(topic='Кино', resource_id='r', source='TG', audience=1000, score=0.)]
        rows[0].update(published_at='2026-11-01T12:00:00Z', horizon_days=7.)
        social = SocialMetricsPredictor().fit(rows, np.array([[100, 3, 1]]),
            document_embeddings=np.ones((1, EMBEDDING_DIMENSIONS)), groups=['g'], article_ids=['a'], snapshots=[])

        with TemporaryDirectory() as directory:
            target, export = (Path(directory) / name for name in ('social.joblib', 'text.joblib'))
            old_text = SimpleNamespace(save=lambda path: path.write_bytes(b'first model'))
            new_text = SimpleNamespace(save=lambda path: path.write_bytes(b'next model'))
            save_model_pair(social, old_text, destination=target, text_export=export)
            first = target.read_bytes()

            def failed_dump(payload, path, **options):
                path.write_bytes(b'incomplete write')
                raise OSError('simulated disk failure')

            with patch('src.social_metrics_prediction.predictor.joblib.dump', side_effect=failed_dump):
                # Use a previously serialized text fixture to isolate failure in social publication.
                with self.assertRaisesRegex(OSError, 'disk failure'):
                    save_model_pair(social, new_text, destination=target, text_export=export)

            self.assertEqual(target.read_bytes(), first)
            self.assertEqual(export.read_bytes(), b'first model')
            restored = SocialMetricsPredictor.load(target)
            self.assertEqual(restored.metadata['text_model_sha256'], sha256(b'first model').hexdigest())
            with patch('src.social_metrics_prediction.model_pair.AssesmentConformPPtextBased.load',
                       side_effect=lambda stream: stream.read()):
                self.assertEqual(load_paired_text(restored), b'first model')
            export.write_bytes(b'wrong file')
            with self.assertRaisesRegex(ValueError, 'differs'):
                load_paired_text(restored, override=export)
