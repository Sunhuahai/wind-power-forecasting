"""Shared similar-day advisory for desktop and web."""
from datetime import timedelta

import numpy as np


def recommend(records, target, speed):
    """Use the nearest 30 complete wind profiles, excluding the issue day and later."""
    prior = [r for r in records if r["day"] < (target-timedelta(days=1)).isoformat()]
    if len(prior) < 30 or len(speed) != 24 or not np.isfinite(speed).all():
        return None
    distances = np.abs(np.array([r["speed"] for r in prior])-speed).mean(axis=1)
    nearest = np.argsort(distances, kind="stable")[:30]
    errors = np.array([prior[i]["errors"] for i in nearest])
    return dict(days=len(nearest), available=len(prior), distance=round(float(distances[nearest].mean()), 2),
                mae=errors.mean(axis=0).round(3).tolist(),
                wins=[int((errors[:, i] < errors[:, 1-i]).sum()) for i in range(2)])
