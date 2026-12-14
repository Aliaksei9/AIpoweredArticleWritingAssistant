"""Publication-age curves and channel history estimated from dated counts."""

from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
from scipy.optimize import nnls

from src.database.time_utils import utc_datetime
from .features import METRICS
from .forecast_context import FORECAST_HORIZON_DAYS, validate_horizon


FEATURE_VERSION = 'metric-age-curve-v2'
DAY_SECONDS = 86400
AGE_BOUNDARIES = np.array([0., 1., 3., FORECAST_HORIZON_DAYS])
GROWTH_FIELDS = ('daily_growth_0_24h', 'daily_growth_24_72h', 'daily_growth_72_168h')
STAGES = len(AGE_BOUNDARIES) - 1


def age_exposure(age_days, boundaries=AGE_BOUNDARIES):
    """Days spent in each stage at the observation age, including partial days."""
    ages = np.asarray(age_days, dtype=float)[..., None]
    return np.clip(ages - boundaries[:-1], 0., np.diff(boundaries))


class MetricAgeHistory:
    """Fit signed channel rates from elapsed time and changes in archived counts."""

    def __init__(self, snapshots, *, prior_weight=5.):
        self.prior_weight = prior_weight
        readings = defaultdict(dict)
        for row in snapshots:
            readings[str(row['article_id'])][utc_datetime(row['collected_at'])] = row
        events = defaultdict(list)
        self.article_count = 0
        self.pairs_by_stage = np.zeros(STAGES, dtype=int)
        for by_time in readings.values():
            ordered = sorted(by_time.items())
            has_pair = False
            for (start, first), (end, second) in zip(ordered, ordered[1:]):
                if (end - start).total_seconds() < DAY_SECONDS / 4 or first['text'] != second['text']:
                    continue
                published = utc_datetime(first['published_at'])
                ages = [(when - published).total_seconds() / DAY_SECONDS for when in (start, end)]
                if ages[0] < 0 or ages[1] > FORECAST_HORIZON_DAYS:
                    continue
                exposure = np.diff(age_exposure(ages), axis=0)[0]
                elapsed = exposure.sum()
                audience = (first['audience'] + second['audience']) / 2
                if audience <= 0:
                    continue
                changes = np.asarray([second[metric] - first[metric] for metric in METRICS]) * (1000. / audience)
                gram = np.outer(exposure, exposure) / elapsed
                rhs = np.outer(exposure, changes) / elapsed
                event = end.timestamp(), gram, rhs
                events[second['source'], str(second['resource_id'])].append(event)
                events[second['source'], None].append(event)
                self.pairs_by_stage += exposure > 0
                has_pair = True
            self.article_count += has_pair
        self.series = {}
        for key, values in events.items():
            stamps, gram, rhs = zip(*sorted(values, key=lambda value: value[0]))
            self.series[key] = (
                np.asarray(stamps),
                np.concatenate([np.zeros((1, STAGES, STAGES)), np.cumsum(gram, axis=0)]),
                np.concatenate([np.zeros((1, STAGES, len(METRICS))), np.cumsum(rhs, axis=0)]),
            )

    @property
    def stage_count(self):
        return len(self.pairs_by_stage)

    def rates(self, rows):
        platform = self._lookup(rows, platform=True)
        identity = np.eye(self.stage_count)
        prior = np.linalg.solve(platform[0] + identity, platform[1])
        channel = self._lookup(rows, platform=False)
        regularization = self.prior_weight * identity
        return np.linalg.solve(channel[0] + regularization, channel[1] + self.prior_weight * prior)

    def _lookup(self, rows, *, platform):
        stages = self.stage_count
        gram = np.zeros((len(rows), stages, stages))
        rhs = np.zeros((len(rows), stages, len(METRICS)))
        now = datetime.now(timezone.utc)
        for i, row in enumerate(rows):
            resource = None if platform else str(row['resource_id'])
            series = self.series.get((row['source'], resource))
            if series is not None:
                stamps, sums, targets = series
                cutoff = min(utc_datetime(row['published_at']), now).timestamp()
                index = np.searchsorted(stamps, cutoff, side='left')
                gram[i], rhs[i] = sums[index], targets[index]
        return gram, rhs


def typical_stage_rates(rows, counts, configuration):
    """Learn the platform shape from actual ages after removing channel magnitude."""
    grouped = defaultdict(list)
    audience = np.asarray([row['audience'] for row in rows])
    rates = counts * (1000. / audience[:, None])
    for i, row in enumerate(rows):
        grouped[row['source'], row['resource_id']].append(i)
    relative = np.empty_like(rates)
    weights = np.empty(len(rows))
    for indices in grouped.values():
        relative[indices] = rates[indices] / np.maximum(np.median(rates[indices], axis=0), 1.)
        weights[indices] = 1. / np.sqrt(len(indices))
    exposure = age_exposure([validate_horizon(row['horizon_days']) for row in rows])
    limits = [np.quantile(relative[:, i], configuration[metric].get('quantile', 1.))
              for i, metric in enumerate(METRICS)]
    clipped = np.minimum(relative, limits)
    return np.column_stack([nnls(exposure * weights[:, None], clipped[:, i] * weights)[0]
                            for i in range(len(METRICS))])


def fit_observed_rates(ages, counts, typical_rates):
    """Recover nonnegative stage rates from totals, with an identifiable fallback shape."""
    exposure = age_exposure(ages)
    usable = np.any(exposure @ typical_rates > 0, axis=0)
    prior_shape = np.where(usable, typical_rates, 1.)
    expected = exposure @ prior_shape
    scale = np.sum(expected * counts, axis=0) / np.sum(expected**2, axis=0)
    prior = prior_shape * scale
    if len(ages) == 1:
        return prior
    matrix = np.vstack([exposure, np.eye(STAGES)])
    target = np.vstack([counts, prior])
    return np.column_stack([nnls(matrix, target[:, i])[0] for i in range(len(METRICS))])
