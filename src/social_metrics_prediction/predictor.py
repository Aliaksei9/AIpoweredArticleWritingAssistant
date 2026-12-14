"""Independent social metric models with one complete shared feature schema."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted
from src.model_artifacts import write_artifact

from .features import validate_counts
from src.database.embedding_config import EMBEDDING_DIMENSIONS, EMBEDDING_SIGNATURE
from .unified_features import FEATURE_VERSION, INPUT_FIELDS, document_vectors
from .metric_age_curve import GROWTH_FIELDS
from .curve_models import CURVE_CONFIGURATION, MetricAgeCurves
from .forecast_context import FORECAST_HORIZON_DAYS, forecast_context
from .resources import ResourceInfo, normalize_source, resolve_resource


@dataclass(frozen=True)
class SocialMetricsPrediction:
    views: int
    reactions: int
    comments: int

    def to_dict(self):
        return asdict(self)


class SocialMetricsPredictor(BaseEstimator):
    ARTIFACT_VERSION = 1

    def __init__(self):
        self.resources: list[ResourceInfo] = []
        self.metadata = {}

    @property
    def shared_input_fields(self):
        if getattr(self, 'age_curves_', None) is not None:
            return [*(field for field in INPUT_FIELDS if field != 'horizon_days'), *GROWTH_FIELDS]
        from .growth_history import GROWTH_FIELDS as HISTORY_FIELDS
        if getattr(self.shared_encoder_, 'growth_history', None) is not None:
            return [*INPUT_FIELDS, *HISTORY_FIELDS]
        return list(INPUT_FIELDS)

    def fit(self, rows, counts, *, document_embeddings, groups, snapshots, article_ids,
            configuration=None):
        """Train a curve per metric from out-of-fold text scores and dated observations."""
        counts = validate_counts(counts, len(rows))
        vectors = document_vectors(document_embeddings, len(rows))
        if len(groups) != len(rows) or len(article_ids) != len(rows):
            raise ValueError('Article IDs and text groups must align with training rows')
        if len(set(map(str, article_ids))) != len(rows):
            raise ValueError('Age curve training requires one input row per article')
        if configuration is None:
            configuration = CURVE_CONFIGURATION
        curves = MetricAgeCurves().fit(rows, counts, vectors, snapshots=snapshots,
                                       article_ids=article_ids, groups=groups, configuration=configuration)
        self.age_curves_ = curves
        self.shared_encoder_ = curves.encoder
        self.estimators_ = curves.heads
        self._record_training(rows, dict(configuration=configuration), curves.history)
        return self

    def _record_training(self, rows, selection, history):
        self.encoder_ = self.shared_encoder_.categories
        self.metadata.update(trained_at=datetime.now(timezone.utc).isoformat(),training_rows=len(rows),
            feature_version=self._feature_version(),model_family='independent_models_shared_inputs',
            shared_input_fields=self.shared_input_fields,selection=selection,
            embedding_signature=EMBEDDING_SIGNATURE,embedding_dimensions=EMBEDDING_DIMENSIONS,
            target_horizon_range_days=[min(row['horizon_days'] for row in rows),
                                       max(row['horizon_days'] for row in rows)],
            default_horizon_days=FORECAST_HORIZON_DAYS,
            one_row_per_article=True,score_input='out-of-fold text/topic-only neural predictions')
        if history is not None:
            self.metadata['growth_history_posts'] = history.article_count

    def predict_rows(self, rows, *, document_embeddings=None):
        check_is_fitted(self, "estimators_")
        curves = getattr(self, 'age_curves_', None)
        if curves is not None:
            values = curves.predict_rows(rows, document_embeddings)
        else:
            features = self.shared_encoder_.transform(rows, document_embeddings)
            cache = {}
            values = np.column_stack([head.predict(features, rows, cache=cache) for head in self.estimators_])
        if not np.isfinite(values).all():
            raise RuntimeError('Invalid count prediction')
        return values

    def set_resources(self, resources):
        catalog = list(resources)
        if not all(isinstance(resource, ResourceInfo) for resource in catalog):
            raise ValueError("Resources must be ResourceInfo instances")
        self.resources = catalog
        return self

    def predict(self, topic: str, popularity_score: float, resource, source: str = "TG", *,
                document_embedding=None,published_at=None):
        check_is_fitted(self, "estimators_")
        source = normalize_source(source)
        if source not in self.encoder_.sources_:
            raise ValueError(f"Source has no training data; trained sources: {sorted(self.encoder_.sources_)}")
        info = resolve_resource(self.resources, resource, source)
        row = dict(topic=topic, score=popularity_score, resource_id=info.id,
                   source=info.source, audience=info.audience)
        row.update(forecast_context(published_at))
        values = self.predict_rows([row],document_embeddings=[document_embedding] if document_embedding is not None else None)[0]
        return SocialMetricsPrediction(*[int(v) for v in values])

    def save(self, path):
        check_is_fitted(self, "estimators_")
        payload = dict(artifact_version=self.ARTIFACT_VERSION, feature_version=self._feature_version(), predictor=self)
        write_artifact(path, lambda staged: joblib.dump(payload, staged, compress=3))

    def _feature_version(self):
        curves = getattr(self, 'age_curves_', None)
        return curves.feature_version if curves is not None else FEATURE_VERSION

    @classmethod
    def load(cls, path):
        payload = joblib.load(path)
        if (payload.get("artifact_version") != cls.ARTIFACT_VERSION
                or type(payload.get("predictor")) is not cls):
            raise ValueError("Incompatible social metrics artifact")
        predictor = payload['predictor']
        if not hasattr(predictor, 'shared_encoder_') or payload.get('feature_version') != predictor._feature_version():
            raise ValueError('Incompatible social metrics feature version')
        if (predictor.metadata.get('embedding_signature') != EMBEDDING_SIGNATURE
                or predictor.metadata.get('embedding_dimensions') != EMBEDDING_DIMENSIONS):
            raise ValueError('Social artifact requires a different embedding profile; reembed and retrain')
        return predictor
