"""Means over sites, bootstrap intervals and rank agreement.

`errors` has one row per scan and one column per encoder. All encoders share the same draws, so differences are paired.
The seeds are those of the study, except in `after_ten_scans`: there the study drew other scans, and other draws move an error by about
0.01 years.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def site_means(errors: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Mean error of each site (rows, in alphabetical order) and encoder. The score of an encoder is the mean of its column."""
    return np.stack([errors[sites == s].mean(axis=0) for s in np.unique(sites)])


def after_ten_scans(residuals: np.ndarray, sites: np.ndarray, known: int = 10, fewest: int = 25, draws: int = 20,
                    seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Error at each site once ten of its scans have corrected the offset of the predictions there.

    `residuals` holds predicted minus true ages, one row per scan and one column per encoder. Ten scans of a site are drawn, their mean
    residual is subtracted from the others, and the mean absolute error is read on the others. The result is the mean of 20 draws,
    which all encoders share. Returns the names of the sites with at least 25 scans, and their errors as `site_means` gives them.
    """
    rng = np.random.default_rng(seed)
    names, scans = np.unique(sites, return_counts=True)
    names, errors = names[scans >= fewest], []
    for site in names:
        group = residuals[sites == site]
        orders = [rng.permutation(len(group)) for _ in range(draws)]
        errors.append(np.mean([np.abs(group[o[known:]] - group[o[:known]].mean(axis=0)).mean(axis=0) for o in orders], axis=0))
    return names, np.reshape(errors, (len(names), residuals.shape[1]))


def interval(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bounds of the 95% percentile interval over the first axis."""
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return low, high


def resample_scans(errors: np.ndarray, sites: np.ndarray, draws: int = 5000, seed: int = 44) -> np.ndarray:
    """Bootstrap of the score with the sites fixed: scans are drawn within each site. For cohorts with few sites."""
    rng, names = np.random.default_rng(seed), np.unique(sites)
    out = np.zeros((draws, errors.shape[1]))
    for site in names:
        group = errors[sites == site]
        out += _draw_counts(rng, len(group), draws) @ group / len(group)
    return out / len(names)


def _draw_counts(rng: np.random.Generator, n: int, draws: int, batch: int = 256) -> np.ndarray:
    """How often each of `n` scans is drawn, for every bootstrap sample."""
    counts = [np.zeros((0, n))]
    for start in range(0, draws, batch):
        size = min(batch, draws - start)
        drawn = rng.integers(n, size=(size, n)) + n * np.arange(size)[:, None]
        counts.append(np.bincount(drawn.ravel(), minlength=size * n).reshape(size, n))
    return np.concatenate(counts)


def resample_sites(means: np.ndarray, draws: int = 10000, seed: int = 20261222) -> np.ndarray:
    """Bootstrap of the score over sites, from the output of `site_means`. For cohorts with many sites."""
    drawn = np.random.default_rng(seed).integers(0, len(means), size=(draws, len(means)))
    return means[drawn].mean(axis=1)


def paired_difference(errors: np.ndarray, reference: np.ndarray, sites: np.ndarray, draws: int = 2000,
                      seed: int = 42) -> tuple[float, float, float, float]:
    """Score of one encoder minus the score of a reference: estimate, 95% interval over scans, and sign-flip p value."""
    rng, names, difference = np.random.default_rng(seed), np.unique(sites), errors - reference
    boot, null = np.zeros(draws), np.zeros(draws)
    for site in names:
        d = difference[sites == site]
        boot += d[rng.integers(0, len(d), size=(draws, len(d)))].mean(axis=1) / len(names)
        null += (rng.choice([-1.0, 1.0], size=(draws, len(d))) * d).mean(axis=1) / len(names)
    estimate = float(np.mean([difference[sites == s].mean() for s in names]))
    low, high = interval(boot)
    return estimate, float(low), float(high), (int((np.abs(null) >= abs(estimate)).sum()) + 1) / (draws + 1)


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Adjusted p values that control the false discovery rate."""
    order = np.argsort(p)[::-1]
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum.accumulate(np.asarray(p)[order] * len(p) / np.arange(len(p), 0, -1))
    return adjusted.clip(0, 1)


def spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rank correlation along the last axis."""
    a, b = (rankdata(x, axis=-1) for x in (a, b))
    a, b = (x - x.mean(axis=-1, keepdims=True) for x in (a, b))
    return (a * b).sum(axis=-1) / np.sqrt((a ** 2).sum(axis=-1) * (b ** 2).sum(axis=-1))


def agreement(scores: np.ndarray, means: np.ndarray, draws: int = 10000, seed: int = 20261222) -> tuple[float, float, float]:
    """Spearman's rho between a fixed ranking and the ranking in another cohort, with its interval over the sites of the latter.

    `scores` has one value per encoder; `means` is the output of `site_means` for the other cohort. To compare two rankings
    on the same sites, such as two input routes, pass the site means of both: the sites are then drawn once for the two.
    """
    drawn = resample_sites(means, draws, seed)
    fixed = resample_sites(scores, draws, seed) if scores.ndim == 2 else np.broadcast_to(scores, drawn.shape)
    low, high = interval(spearman(fixed, drawn))
    return float(spearman(scores.mean(axis=0) if scores.ndim == 2 else scores, means.mean(axis=0))), float(low), float(high)


def age_weights(target: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Weights that give the reference scans the age distribution of the target site, in bins of one year."""
    edges = np.arange(np.floor(target.min()), np.ceil(target.max()) + 1.0)
    n = len(edges) - 1
    share = np.bincount(np.clip(np.digitize(target, edges) - 1, 0, n - 1), minlength=n) / len(target)
    bins = np.digitize(reference, edges) - 1
    inside = (bins >= 0) & (bins < n)
    weights = np.zeros(len(reference))
    weights[inside] = share[bins[inside]] / np.bincount(bins[inside], minlength=n)[bins[inside]]
    return weights


def excess_error(errors: np.ndarray, ages: np.ndarray, sites: np.ndarray, target: str, reference: list[str], match_ages: bool = True,
                 draws: int = 10000, seed: int = 20261220) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Error at one site minus the error at reference sites: estimate and 95% interval for every encoder.

    With `match_ages`, the reference scans are first weighted to the ages of the target site.
    """
    rng = np.random.default_rng(seed)
    counts = {s: rng.multinomial(n := int((sites == s).sum()), np.full(n, 1.0 / n), size=draws) for s in np.unique(sites)}
    pooled = np.concatenate([errors[sites == s] for s in reference])
    weights = np.ones(len(pooled))
    if match_ages:
        weights = age_weights(ages[sites == target], np.concatenate([ages[sites == s] for s in reference]))
    drawn = np.concatenate([counts[s] for s in reference], axis=1) * weights
    estimate = errors[sites == target].mean(axis=0) - weights @ pooled / weights.sum()
    boot = counts[target] @ errors[sites == target] / counts[target].shape[1] - drawn @ pooled / drawn.sum(axis=1, keepdims=True)
    return estimate, *interval(boot)
