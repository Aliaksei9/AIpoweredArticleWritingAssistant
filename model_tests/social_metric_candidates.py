"""Candidate model families for module 4; never imported by production code."""

import warnings
import numpy as np

from src.social_metrics_prediction.features import MetricFeatureEncoder, transform_targets, inverse_targets, validate_counts
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

from src.social_metrics_prediction.predictor import SocialMetricsPredictor

MODEL_NAMES = ("gradient_boosting", "random_forest", "catboost", "neural_network")


def create_candidate(name, seed=42, threads=4):
    if name == "gradient_boosting":
        return HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=15,
            min_samples_leaf=20, learning_rate=.05, l2_regularization=2,
            early_stopping=False, random_state=seed)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=200, max_depth=12,
            min_samples_leaf=5, max_features=.8, n_jobs=threads, random_state=seed)
    if name == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=400, depth=6, learning_rate=.04,
            l2_leaf_reg=5, loss_function="RMSE", thread_count=threads,
            random_seed=seed, verbose=False, allow_writing_files=False)
    if name == "neural_network":
        estimator = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32),
            activation="relu", solver="adam", alpha=.1, batch_size=128,
            learning_rate_init=.001, max_iter=300, early_stopping=False,
            n_iter_no_change=300, random_state=seed))
        return TransformedTargetRegressor(regressor=estimator, transformer=StandardScaler())
    raise ValueError(f"Unknown candidate {name}")


def fit_shared_predictor(rows, counts, *, document_embeddings, groups=None, configuration=None, snapshots=None):
    """Fit the shared-feature reference used to evaluate the metric-specific curves."""
    from src.social_metrics_prediction.growth_history import ChannelGrowthHistory
    from src.social_metrics_prediction.unified_models import fit_heads
    from src.social_metrics_prediction.unified_features import document_vectors

    model = SocialMetricsPredictor()
    history = ChannelGrowthHistory(snapshots) if snapshots is not None else None
    model.shared_encoder_, model.estimators_, selection = fit_heads(
        rows, validate_counts(counts, len(rows)), document_vectors(document_embeddings, len(rows)), groups,
        configuration=configuration, growth_history=history)
    model._record_training(rows, selection, history)
    return model


class CandidateSocialMetricsPredictor(SocialMetricsPredictor):
    """Single-output candidate regressors compared on the original tabular inputs."""

    def __init__(self, name, seed=42, threads=4):
        super().__init__()
        self.name, self.seed, self.threads = name, seed, threads

    def fit(self, rows, counts):
        self.encoder_ = MetricFeatureEncoder().fit(rows)
        features = self.encoder_.transform(rows)
        targets = transform_targets(validate_counts(counts, len(rows)), rows)
        audience = np.asarray([row['audience'] for row in rows], dtype=float)
        weights = (audience / audience.max()) ** 2
        weights /= weights.mean()
        weight_key = 'mlpregressor__sample_weight' if self.name == 'neural_network' else 'sample_weight'
        self.estimators_ = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            for i in range(targets.shape[1]):
                estimator = create_candidate(self.name, self.seed + i, self.threads)
                self.estimators_.append(estimator.fit(features, targets[:, i], **{weight_key: weights}))
        self.metadata.update(model_family=self.name, training_rows=len(rows))
        return self

    def predict_rows(self, rows):
        features = self.encoder_.transform(rows)
        predictions = np.column_stack([estimator.predict(features) for estimator in self.estimators_])
        return inverse_targets(predictions, rows)

    def _feature_version(self):
        from src.social_metrics_prediction.features import FEATURE_VERSION
        return FEATURE_VERSION


class ResourceMeanBaseline:
    """Arithmetic mean counts per subscriber, separately for each resource."""
    def fit(self, rows, counts):
        import numpy as np
        rates = counts / np.asarray([r["audience"] for r in rows])[:, None]
        self.global_mean = rates.mean(axis=0)
        keys = [(r["source"], r["resource_id"]) for r in rows]
        self.means = {key: rates[[i for i, k in enumerate(keys) if k == key]].mean(axis=0)
                      for key in set(keys)}
        return self

    def predict_rows(self, rows):
        import numpy as np
        return np.rint([self.means.get((r["source"], r["resource_id"]), self.global_mean)
                        * r["audience"] for r in rows])
