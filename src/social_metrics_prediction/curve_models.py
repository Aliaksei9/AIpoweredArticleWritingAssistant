"""Independent social metric regressors that integrate rates over publication age."""

from collections import defaultdict

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.assesment_conform_of_PP_text_based.dataset import text_group
from src.database.embedding_config import EMBEDDING_DIMENSIONS
from src.database.time_utils import utc_datetime
from .features import METRICS
from .forecast_context import FORECAST_HORIZON_DAYS, validate_horizon
from .metric_age_curve import (DAY_SECONDS, FEATURE_VERSION, GROWTH_FIELDS,
                               MetricAgeHistory, age_exposure, fit_observed_rates, typical_stage_rates)
from .unified_features import UnifiedFeatureEncoder
from .unified_models import UnifiedRateModel


# Per-metric settings selected in the experiment and used for production training.
CURVE_CONFIGURATION = {
    'views': dict(family='neighbours', neighbours=5, same_resource=True, context_weight=0.1,
                  quantile=0.95, strength=1.0, temperature=4.0),
    'reactions': dict(family='neighbours', neighbours=5, same_resource=True, context_weight=0.003,
                      quantile=0.9, strength=1.25, temperature=0.25),
    'comments': dict(family='neighbours', neighbours=5, same_resource=True, context_weight=0.01,
                     quantile=0.85, strength=0.5, temperature=0.06),
}


def training_observations(rows, counts, article_ids, groups, snapshots):
    """Use the original observation and compatible archive readings of each training post."""
    keys = {str(article): i for i, article in enumerate(article_ids)}
    observations = defaultdict(dict)
    for snapshot in snapshots:
        i = keys.get(str(snapshot['article_id']))
        if i is None:
            continue
        row = rows[i]
        if (str(snapshot['resource_id']) != row['resource_id'] or snapshot['source'] != row['source']
                or (snapshot.get('group') or text_group(snapshot['text'])) != groups[i]):
            continue
        published = utc_datetime(row['published_at'])
        if published != utc_datetime(snapshot['published_at']):
            continue
        age = (utc_datetime(snapshot['collected_at']) - published).total_seconds() / DAY_SECONDS
        if 0 < age <= FORECAST_HORIZON_DAYS and snapshot['audience'] > 0:
            values = np.asarray([snapshot[metric] for metric in METRICS], dtype=float)
            observations[i][age] = values * (1000. / snapshot['audience'])
    for i, row in enumerate(rows):
        audience = row['audience']
        recorded = observations.get(i, {})
        recorded[validate_horizon(row['horizon_days'])] = counts[i] * (1000. / audience)
        yield list(recorded), np.asarray(list(recorded.values())), audience


class MetricCurveHead:
    def __init__(self, model, strength):
        self.model = model
        self.strength = strength
        self.growth_scaler = StandardScaler()

    def fit(self, shared, growth, rows, rates):
        self.growth_scaler.fit(growth)
        self.model.fit(self._with_growth(shared, growth), rows, rates)
        return self

    def _with_growth(self, shared, growth):
        # The last block must remain the document vector for the neighbour metric.
        return np.column_stack([shared[:, :-EMBEDDING_DIMENSIONS], self.growth_scaler.transform(growth),
                                shared[:, -EMBEDDING_DIMENSIONS:]]).astype(np.float32)

    def predict(self, shared, growth, rows, exposure):
        features = self._with_growth(shared, growth)
        base = self.model.prior.predict(rows)
        raw = self.model.raw(features, rows)
        daily_rates = np.maximum(0., base + self.strength * (raw - base))
        return np.rint(np.sum(daily_rates * exposure, axis=1))


class MetricAgeCurves:
    feature_version = FEATURE_VERSION

    def fit(self, rows, counts, vectors, *, snapshots, article_ids, groups, configuration):
        self.history = MetricAgeHistory(snapshots)
        self.encoder = UnifiedFeatureEncoder(include_horizon=False).fit(rows, vectors)
        shared = self.encoder.transform(rows, vectors)
        history = self.history.rates(rows)
        observations = training_observations(rows, counts, article_ids, groups, snapshots)
        typical_rates = typical_stage_rates(rows, counts, configuration)
        rates = np.asarray([fit_observed_rates(ages, values, typical_rates) * (audience / 1000.)
                            for ages, values, audience in observations])
        self.heads = []
        for i, metric in enumerate(METRICS):
            params = dict(configuration[metric])
            head = MetricCurveHead(UnifiedRateModel(**{k: v for k, v in params.items() if k != 'strength'}),
                                   params.get('strength', 1.))
            own_growth = history[:, :len(GROWTH_FIELDS), i]
            self.heads.append(head.fit(shared, own_growth, rows, rates[:, :, i]))
        return self

    def predict_rows(self, rows, vectors):
        shared = self.encoder.transform(rows, vectors)
        history = self.history.rates(rows)
        ages = [validate_horizon(row.get('horizon_days', FORECAST_HORIZON_DAYS)) for row in rows]
        exposure = age_exposure(ages)
        return np.column_stack([head.predict(shared, history[:, :len(GROWTH_FIELDS), i], rows, exposure)
                                for i, head in enumerate(self.heads)])
