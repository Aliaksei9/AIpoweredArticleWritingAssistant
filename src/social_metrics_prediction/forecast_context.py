"""Observed metric ages for training; a fixed seven-day production forecast."""
from datetime import datetime,timedelta,timezone
import math
from src.database.time_utils import utc_datetime

FORECAST_HORIZON_DAYS=7.
MIN_HORIZON_DAYS=2.
LEGACY_MAX_HORIZON_DAYS=14.
PUBLICATION_TIMEZONE=timezone(timedelta(hours=3))


def validate_horizon(value, *, max_days=FORECAST_HORIZON_DAYS):
    if isinstance(value,bool):raise ValueError('Horizon must be a number of days')
    try:value=float(value)
    except (TypeError,ValueError,OverflowError) as error:raise ValueError('Horizon must be a number of days') from error
    if not math.isfinite(value) or not MIN_HORIZON_DAYS<=value<=max_days:
        raise ValueError(f'Observation age must be between {MIN_HORIZON_DAYS:g} and {max_days:g} days')
    return value


def observation_horizon(published_at,collected_at):
    return (utc_datetime(collected_at,field='collected_at')-utc_datetime(published_at)).total_seconds()/86400.


def closest_training_snapshots(snapshots):
    """Pick one usable count target per article, at its actual age nearest seven days."""
    selected = {}
    for row in snapshots:
        try:
            age = validate_horizon(observation_horizon(row['published_at'], row['collected_at']))
        except (TypeError, ValueError):
            continue
        article = str(row['article_id'])
        distance = abs(age - FORECAST_HORIZON_DAYS)
        if article not in selected or distance < abs(selected[article][0] - FORECAST_HORIZON_DAYS):
            selected[article] = age, row
    return selected


def forecast_context(published_at=None):
    publication=utc_datetime(published_at or datetime.now(timezone.utc))
    return dict(published_at=publication.isoformat(),horizon_days=FORECAST_HORIZON_DAYS,
                fixed_horizon=True,
                forecast_at=(publication+timedelta(days=FORECAST_HORIZON_DAYS)).isoformat())
