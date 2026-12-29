import numpy as np
import pytest
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsRegressor

from frozenmri import probes


@pytest.fixture(scope="module")
def cohort():
    rng = np.random.default_rng(0)
    sites = np.repeat(["a", "b", "c", "d"], [90, 60, 80, 70])
    age = rng.uniform(5, 20, len(sites))
    x = rng.normal(size=(len(sites), 50)) + np.outer(age / 5, rng.normal(size=50) > 0.8)
    x[:, 3] = 7.0  # a constant channel
    return x, age, sites


def test_ridge_is_ridge_with_leave_one_out_penalty(cohort):
    x, age, sites = cohort
    train, test = probes.standardise(x[sites != "a"], x[sites == "a"])
    expected = RidgeCV(alphas=probes.PENALTIES).fit(train, age[sites != "a"]).predict(test)
    assert np.allclose(probes.ridge(x[sites != "a"], age[sites != "a"], x[sites == "a"]), expected, atol=1e-6)


def test_ridge_penalty_with_more_channels_than_scans():
    """Here an inexact leave-one-out error, one that forgets the fitted mean, picks the smallest penalty."""
    rng = np.random.default_rng(1)
    factors = rng.normal(size=(120, 10))
    x, age = factors @ rng.normal(size=(10, 300)) + rng.normal(size=(120, 300)), 12 + 2 * factors[:, 0] + 2 * rng.normal(size=120)
    train, test = probes.standardise(x[:60], x[60:])
    y = age[:60]
    rest = [np.arange(60) != i for i in range(60)]
    left_out = [np.mean([(Ridge(a).fit(train[r], y[r]).predict(train[~r])[0] - y[~r][0]) ** 2 for r in rest]) for a in probes.PENALTIES]
    best = probes.PENALTIES[np.argmin(left_out)]
    assert best > probes.PENALTIES[0]
    assert np.allclose(probes.ridge(x[:60], y, x[60:]), Ridge(best).fit(train, y).predict(test), atol=1e-6)


def test_neighbours(cohort):
    x, age, sites = cohort
    train, test = probes.standardise(x[sites != "a"], x[sites == "a"])
    options = [KNeighborsRegressor(k).fit(train, age[sites != "a"]).predict(test) for k in probes.NEIGHBOURS]
    predicted = probes.neighbours(x[sites != "a"], age[sites != "a"], x[sites == "a"], sites[sites != "a"])
    assert min(np.abs(predicted - o).max() for o in options) < 1e-9


@pytest.mark.parametrize("name", probes.AGE_PROBES)
def test_probe_finds_age_and_never_sees_the_held_out_site(cohort, name):
    x, age, sites = cohort
    predicted = probes.leave_one_site_out(probes.AGE_PROBES[name], x, age, sites)
    assert np.abs(predicted - age).mean() < 0.6 * np.abs(age - age.mean()).mean()
    changed = np.where(sites == "b", -100.0, age)
    again = probes.leave_one_site_out(probes.AGE_PROBES[name], x, changed, sites)
    assert np.array_equal(predicted[sites == "b"], again[sites == "b"])


def test_probe_never_sees_another_collection_of_the_institution(cohort):
    x, age, sites = cohort
    institutions = np.where(sites == "c", "b", sites)  # b and c are two collections of one institution
    predicted = probes.leave_one_site_out(probes.ridge, x, age, sites, institutions)
    assert np.array_equal(predicted[sites == "b"], probes.ridge(x[institutions != "b"], age[institutions != "b"], x[sites == "b"]))
    assert np.array_equal(predicted[sites == "a"], probes.leave_one_site_out(probes.ridge, x, age, sites)[sites == "a"])
    with pytest.raises(ValueError, match="no site is left"):
        probes.leave_one_site_out(probes.ridge, x, age, sites, np.full(len(sites), "one"))


def test_logistic_and_moved_probe(cohort):
    x, age, sites = cohort
    old = (age > 12).astype(int)
    assert roc_auc_score(old, probes.leave_one_site_out(probes.logistic, x, old, sites)) > 0.8
    assert np.abs(probes.moved(x, age, sites, x[:50]) - age[:50]).mean() < 2


@pytest.mark.parametrize("channels", (50, 1100))
def test_site_decodability(channels):
    rng = np.random.default_rng(1)
    sites = np.repeat(["a", "b", "c"], 60)
    x = rng.normal(size=(180, channels))
    assert probes.site_decodability(x, sites) < 0.65
    x[sites == "b", :5] += 4
    x[sites == "c", 5:10] += 4
    assert probes.site_decodability(x, sites) > 0.95
