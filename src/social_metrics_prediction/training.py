"""Cross-fitting the upstream neural network for training without target leakage."""

import numpy as np
from sklearn.model_selection import GroupKFold

from src.assesment_conform_of_PP_text_based import AssesmentConformPPtextBased
from src.assesment_conform_of_PP_text_based.dataset import text_group
from src.database.time_utils import utc_datetime
from .features import METRICS
from .forecast_context import FORECAST_HORIZON_DAYS, observation_horizon, validate_horizon


def cross_fitted_scores(features, labels, groups, *, folds=3, seed=42, threads=4,
                        on_progress=None, factory=None, eligible_training_indices=None):
    """Each row's score is predicted by a model that never saw its text group.

    Caller must pass training rows only. Fitted upstream models are discarded;
    the final module-3 artifact is trained separately on all training rows.
    """
    features, labels, groups = np.asarray(features), np.asarray(labels), np.asarray(groups)
    if len(features) != len(labels) or len(groups) != len(labels) or len(set(groups)) < folds:
        raise ValueError("Cross-fitting requires aligned rows and enough distinct text groups")
    predictions = np.full(len(labels), np.nan)
    audit = []
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (train, validation) in enumerate(splitter.split(features, labels, groups), 1):
        if eligible_training_indices is not None:
            train=train[np.isin(train,np.asarray(eligible_training_indices,dtype=int))]
            if not len(train):raise ValueError('No canonical text labels in an upstream training fold')
        if on_progress:
            on_progress(f"Text neural network: cross-fit {fold}/{folds}")
        model = factory() if factory else AssesmentConformPPtextBased(seed=seed, num_threads=threads)
        model.train_features(features[train], labels[train])
        predictions[validation] = model.model.predict(features[validation])
        audit.append(dict(train_indices=train.tolist(), validation_indices=validation.tolist()))
    if not np.isfinite(predictions).all():
        raise RuntimeError("Incomplete out-of-fold score predictions")
    return predictions, audit


def train_text_head(encoder, features, scores, *, seed=42, threads=4):
    assessment = AssesmentConformPPtextBased(encoder=encoder, seed=seed, num_threads=threads)
    return assessment.train_features(features, scores)


def snapshot_training_targets(rows, counts, article_ids, groups, snapshots):
    """Prefer the real observation closest to day seven for each input article."""
    inputs = [dict(row) for row in rows]
    targets = np.array(counts, copy=True)
    indices = {str(article): i for i, article in enumerate(article_ids)}
    changed = set()
    for snapshot in snapshots:
        idx = indices.get(str(snapshot['article_id']))
        if idx is None:
            continue
        row = inputs[idx]
        try:
            if row.get('published_at') and utc_datetime(row['published_at']) != utc_datetime(snapshot['published_at']):
                continue
            age = validate_horizon(observation_horizon(snapshot['published_at'], snapshot['collected_at']))
        except ValueError:
            continue
        if abs(age - FORECAST_HORIZON_DAYS) >= abs(row['horizon_days'] - FORECAST_HORIZON_DAYS):
            continue
        group = snapshot.get('group') or text_group(snapshot['text'])
        if group != groups[idx] or str(snapshot['resource_id']) != row['resource_id']:
            continue
        row.update(horizon_days=age, audience=snapshot['audience'])
        targets[idx] = [snapshot[name] for name in METRICS]
        changed.add(idx)
    return inputs, targets, len(changed)
