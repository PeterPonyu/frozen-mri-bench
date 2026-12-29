import numpy as np
from scipy.stats import false_discovery_control, spearmanr

from frozenmri import stats


def cohort(seed=0, sizes=(40, 90, 60, 25)):
    rng = np.random.default_rng(seed)
    sites = np.repeat(list("abcd")[:len(sizes)], sizes)
    return np.abs(rng.normal(size=(len(sites), 6))) * np.linspace(1, 2, 6), sites


def test_score_weights_every_site_equally():
    errors, sites = cohort()
    assert np.allclose(stats.site_means(errors, sites).mean(axis=0), np.mean([errors[sites == s].mean(axis=0) for s in "abcd"], axis=0))


def test_error_after_ten_scans_against_a_plain_loop():
    """Made-up residuals of two encoders. Every site shifts them, by another amount for each encoder."""
    rng = np.random.default_rng(5)
    sites = rng.permutation(np.repeat(["a", "b", "c"], [60, 24, 31]))
    shift = {"a": (2.0, -1.0), "b": (0.0, 3.0), "c": (-1.5, 0.5)}
    residuals = rng.normal(size=(115, 2)) + np.array([shift[s] for s in sites])
    names, means = stats.after_ten_scans(residuals, sites)
    assert names.tolist() == ["a", "c"]  # b has fewer than 25 scans
    draw = np.random.default_rng(42)
    for site, found in zip(names, means):
        scans = [pair for pair, s in zip(residuals.tolist(), sites) if s == site]
        total = [0.0, 0.0]
        for _ in range(20):
            order = draw.permutation(len(scans)).tolist()
            for encoder in (0, 1):
                offset = sum(scans[i][encoder] for i in order[:10]) / 10
                errors = [abs(scans[i][encoder] - offset) for i in order[10:]]
                total[encoder] += sum(errors) / len(errors) / 20
        assert np.allclose(found, total, atol=1e-12)


def test_ten_scans_remove_the_shift_of_a_site():
    rng = np.random.default_rng(6)
    sites, noise = np.repeat(["a", "b"], 4000), rng.normal(size=(8000, 3))
    shifted = noise + np.where(sites == "a", 4.0, -2.0)[:, None]
    _, means = stats.after_ten_scans(shifted, sites)
    assert np.allclose(means, stats.after_ten_scans(noise, sites)[1], atol=1e-12)
    assert np.allclose(means, np.sqrt(2 / np.pi * 1.1), atol=0.06)  # noise of the scan plus that of a mean of ten
    assert stats.after_ten_scans(shifted[:24], sites[:24])[1].shape == (0, 3)


def test_intervals_have_the_expected_width():
    errors, sites = cohort()
    low, high = stats.interval(stats.resample_scans(errors, sites))
    expected = 2 * 1.96 * np.sqrt(np.mean([errors[sites == s].var(axis=0) / (sites == s).sum() for s in "abcd"], axis=0) / 4)
    assert np.allclose(high - low, expected, rtol=0.06)
    means = np.random.default_rng(1).normal(3, 1, (30, 2))
    low, high = stats.interval(stats.resample_sites(means))
    assert np.allclose(high - low, 2 * 1.96 * means.std(axis=0) / np.sqrt(30), rtol=0.05)


def test_paired_difference():
    errors, sites = cohort()
    estimate, low, high, p = stats.paired_difference(errors[:, 5], errors[:, 0], sites)
    assert low < estimate < high and low > 0 and p < 0.01
    assert stats.paired_difference(errors[:, 0], errors[:, 0], sites) == (0, 0, 0, 1)


def test_false_discovery_rate():
    p = np.random.default_rng(2).random(15) ** 3
    assert np.allclose(stats.benjamini_hochberg(p), false_discovery_control(p))


def test_rank_agreement():
    means = np.random.default_rng(3).normal(size=(12, 9)) * 0.3 + np.linspace(1, 2, 9)
    fixed = np.linspace(1, 2, 9)
    rho, low, high = stats.agreement(fixed, means)
    assert np.isclose(rho, spearmanr(fixed, means.mean(axis=0)).statistic) and low <= rho <= high
    assert stats.agreement(means, 2 * means + 1) == (1, 1, 1)


def test_age_matching_removes_an_error_that_only_follows_age():
    rng = np.random.default_rng(4)
    age = np.concatenate([rng.uniform(6, 20, 900), rng.uniform(12, 20, 300)])
    sites = np.repeat(["young", "old"], [900, 300])
    errors = np.floor(age)[:, None] / 10 + rng.normal(0, 0.05, (1200, 2))
    raw, low, _ = stats.excess_error(errors, age, sites, "old", ["young"], match_ages=False)
    assert (raw > 0.2).all() and (low > 0.2).all()
    matched, low, high = stats.excess_error(errors, age, sites, "old", ["young"])
    assert np.abs(matched).max() < 0.02 and (low < 0).all() and (high > 0).all() and (high - low < 0.1).all()
