"""Growth of earlier publications, available as of the prediction time."""

from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from src.database.time_utils import utc_datetime
from .features import METRICS


GROWTH_FIELDS = tuple(f"historical_daily_log_growth_{metric}" for metric in METRICS) + (
    "historical_growth_posts",
)


class ChannelGrowthHistory:
    """Build cumulative aggregates of observed pairs for channels and platforms."""

    def __init__(self, snapshots, *, prior_posts=5):
        by_article = defaultdict(list)
        for row in snapshots:
            by_article[str(row["article_id"])].append(row)

        events = defaultdict(list)
        self.article_count = 0
        for rows in by_article.values():
            readings = {utc_datetime(row["collected_at"]): row for row in rows}
            ordered = sorted(readings.items())
            for (start, first), (end, second) in zip(ordered, ordered[1:]):
                hours = (end - start).total_seconds() / 3600
                if hours < 6 or first["text"] != second["text"]:
                    continue
                # Use signed growth: readers can remove reactions or comments.
                a = np.array([first[name] for name in METRICS], dtype=float)
                b = np.array([second[name] for name in METRICS], dtype=float)
                growth = (np.log1p(b) - np.log1p(a)) * 24 / hours
                source = second["source"]
                resource = str(second["resource_id"])
                # Each post contributes once so frequently sampled posts cannot dominate.
                events[source, resource].append((end.timestamp(), growth))
                events[source, None].append((end.timestamp(), growth))
                self.article_count += 1
                break

        self.prior_posts = prior_posts
        self.series = self._cumulative(events)

    @staticmethod
    def _cumulative(events):
        series = {}
        for key, values in events.items():
            values.sort(key=lambda pair: pair[0])
            stamps, growth = zip(*values)
            series[key] = np.asarray(stamps), np.vstack([np.zeros(len(METRICS)), np.cumsum(growth, axis=0)])
        return series

    @staticmethod
    def _at(series, key, cutoff):
        if key not in series:
            return 0, np.zeros(len(METRICS))
        times, sums = series[key]
        n = int(np.searchsorted(times, cutoff, side="left"))
        return n, sums[n]

    def transform(self, rows):
        result = []
        now = datetime.now(timezone.utc)
        for row in rows:
            cutoff = min(utc_datetime(row["published_at"]), now).timestamp()
            source, resource = row["source"], str(row["resource_id"])
            n, subtotal = self._at(self.series, (source, resource), cutoff)
            source_n, source_total = self._at(self.series, (source, None), cutoff)
            # Smooth against the platform average for channels with few observations.
            reference = source_total / max(1, source_n)
            smoothed = (subtotal + self.prior_posts * reference) / (n + self.prior_posts)
            result.append([*smoothed, np.log1p(n)])
        return np.asarray(result)
