"""One publication window for production training reads and archived measurements."""

from datetime import datetime, timedelta, timezone

from .time_utils import utc_datetime


MAX_TRAINING_ARTICLE_AGE_DAYS = 7


def training_bounds(as_of=None):
    end = datetime.now(timezone.utc) if as_of is None else utc_datetime(as_of, field='training_as_of')
    return end - timedelta(days=MAX_TRAINING_ARTICLE_AGE_DAYS), end


def snapshots_in_training_window(snapshots, as_of):
    start, end = training_bounds(as_of)
    selected = []
    for row in snapshots:
        try:
            published = utc_datetime(row.get('published_at'))
            collected = utc_datetime(row.get('collected_at'), field='collected_at')
        except ValueError:
            continue
        if start <= published <= collected <= end:
            selected.append(row)
    return selected


def training_window_report(as_of):
    start, end = training_bounds(as_of)
    return dict(training_as_of=end.isoformat(), training_published_since=start.isoformat(),
                max_training_article_age_days=MAX_TRAINING_ARTICLE_AGE_DAYS)
