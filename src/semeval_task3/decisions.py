"""Per-word decision thresholds for Subtask 2.

The official metric scores each target word separately.  Scores are not on a
comparable scale across words, so a single global threshold is a poor decision
rule.  These helpers derive a threshold from one word's scores alone (no gold),
which makes them valid for unseen test words.
"""
import numpy as np


def median_threshold(values):
    return float(np.median(values))


def quantile_threshold(values, quantile):
    """Threshold keeping roughly the top ``quantile`` fraction positive."""
    values = np.sort(np.asarray(values, dtype=float))
    if not len(values):
        raise ValueError('Empty score vector')
    count = max(1, min(len(values), int(round(quantile * len(values)))))
    return float(values[len(values) - count])


def otsu_threshold(values):
    """Split point maximising between-class variance; None when undefined."""
    values = np.sort(np.asarray(values, dtype=float))
    if len(values) < 2 or values[0] == values[-1]:
        return None
    cumulative = np.cumsum(values)
    left = np.arange(1, len(values))
    right = len(values) - left
    mean_left = cumulative[:-1] / left
    mean_right = (cumulative[-1] - cumulative[:-1]) / right
    variance = left * right * (mean_left - mean_right) ** 2
    index = int(np.argmax(variance))
    middle = values[index] / 2 + values[index + 1] / 2
    return float(middle if middle > values[index] else values[index + 1])


def _signed_power(values, exponent):
    return np.sign(values) * np.abs(values) ** exponent


def transformed_otsu_threshold(values, exponent=0.6):
    """Otsu on sign-preserving power scores, mapped back to the input scale.

    Raw yes/no log-odds have heavy tails (very confident negatives dominate the
    between-class variance); a concave power transform (``exponent < 1``)
    compresses those tails and moves the split to the score bulk.  ``0`` is the
    meaningful log-odds origin, so the transform is applied on the raw scale.
    """
    if not np.isfinite(exponent) or exponent <= 0:
        raise ValueError(f'exponent must be a positive finite number, got {exponent!r}')
    values = np.asarray(values, dtype=float)
    transformed = _signed_power(values, exponent)
    threshold = otsu_threshold(transformed)
    if threshold is None:
        return None
    inverse = _signed_power(np.asarray(threshold), 1.0 / exponent)
    return float(inverse)


def gmm_threshold(values):
    """Posterior-0.5 crossing of a two-component Gaussian mixture."""
    from sklearn.mixture import GaussianMixture
    values = np.asarray(values, dtype=float).reshape(-1, 1)
    if len(values) < 4 or np.unique(values).size < 2:
        return None
    try:
        model = GaussianMixture(2, n_init=3, random_state=0).fit(values)
    except ValueError:
        return None
    high = int(np.argmax(model.means_.ravel()))
    low = 1 - high
    grid = np.linspace(values.min(), values.max(), 2001)
    posterior = model.predict_proba(grid.reshape(-1, 1))[:, high]
    above = np.flatnonzero(posterior >= 0.5)
    if not len(above):
        return None
    index = int(above[0])
    if index == 0:
        return float(grid[0])
    crossing = (grid[index - 1] + grid[index]) / 2
    return float(crossing)


def threshold_for(rule, values, policy):
    if rule == 'quantile':
        return quantile_threshold(values, policy['quantile'])
    if rule == 'otsu':
        return otsu_threshold(values)
    if rule == 'gmm':
        return gmm_threshold(values)
    raise ValueError(f'Unknown per-word rule: {rule}')