import numpy as np
from scipy.stats import rankdata

ALPHA = 0.05
DISTANCE_EDGES = [0.25, 0.5, 1.0, 2.0, 5.0]


def bootstrap_mean(values, curves, *, all_curves=None, resamples=1000, seed=2026):
    ids = np.unique(curves if all_curves is None else all_curves)
    index = np.searchsorted(ids, curves)
    totals = np.bincount(index, weights=np.asarray(values, float), minlength=len(ids))
    counts = np.bincount(index, minlength=len(ids)).astype(float)
    draws = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1.0 / len(ids)), size=resamples)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = (draws.astype(float) @ totals) / (draws.astype(float) @ counts)
    low, high = np.nanpercentile(means, [2.5, 97.5])
    return float(totals.sum() / counts.sum()), float(low), float(high)


def auc(score, failed):
    failed = np.asarray(failed, bool)
    n_failed, n_other = int(failed.sum()), int((~failed).sum())
    ranks = rankdata(score)
    return float((ranks[failed].sum() - n_failed * (n_failed + 1) / 2) / (n_failed * n_other))


def conformal_quantile(losses, alpha=ALPHA):
    losses = np.sort(np.asarray(losses, float))
    k = int(np.ceil((len(losses) + 1) * (1.0 - alpha)))
    return float(losses[k - 1]) if 0 < k <= len(losses) else np.inf


def distance_bin(distance):
    return np.digitize(np.asarray(distance, float), DISTANCE_EDGES, right=True)


def single_bound(calibration_loss, size):
    return np.full(size, min(conformal_quantile(calibration_loss), 1.0))


def binned_bound(calibration_loss, calibration_distance, distance):
    calibration_bin = distance_bin(calibration_distance)
    limits = np.array([conformal_quantile(calibration_loss[calibration_bin == k]) for k in range(len(DISTANCE_EDGES) + 1)])
    return np.minimum(limits[distance_bin(distance)], 1.0)


def folds(curves, count=5, seed=2026):
    ids = np.unique(curves)
    order = np.random.default_rng(seed).permutation(len(ids))
    fold = np.empty(len(ids), int)
    fold[order] = np.arange(len(ids)) % count
    return fold[np.searchsorted(ids, curves)]
