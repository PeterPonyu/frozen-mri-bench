"""Probes on frozen features. Each one is fitted on some sites and predicts the scans of a site it has not seen.

Every choice, such as a penalty or the number of neighbours, is made inside the training sites.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

PENALTIES = np.logspace(-2, 5, 29)
NEIGHBOURS = (5, 10, 20, 50)
WEIGHT_DECAYS = (1e-4, 1e-3, 1e-2)


def standardise(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """z-scores with the mean and deviation of the training scans, without nearly constant channels, clipped at 10."""
    mean, sd = train.mean(axis=0), train.std(axis=0)
    keep = sd > 1e-4
    if keep.sum() < 4:
        keep = sd > 1e-12
    return tuple(np.clip((x[:, keep] - mean[keep]) / sd[keep], -10, 10) for x in (train, test))


def ridge(train: np.ndarray, y: np.ndarray, test: np.ndarray, sites: np.ndarray | None = None) -> np.ndarray:
    """Ridge regression. The penalty has the smallest exact leave-one-out error on the training scans."""
    train, test = standardise(train, test)
    u, s, vt = np.linalg.svd(train, full_matrices=False)
    target = u.T @ (y - y.mean())
    best = np.inf
    for penalty in PENALTIES:
        shrink = s ** 2 / (s ** 2 + penalty)
        residual = y - y.mean() - u @ (shrink * target)
        error = np.mean((residual / np.maximum(1.0 - 1.0 / len(y) - u ** 2 @ shrink, 1e-9)) ** 2)  # 1/n: the mean is fitted too
        if error < best:
            best, coef = error, vt.T @ (s / (s ** 2 + penalty) * target)
    return test @ coef + y.mean()


def neighbours(train: np.ndarray, y: np.ndarray, test: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Mean age of the nearest training scans. Their number is chosen by leaving out one training site at a time."""

    def predict(train, y, test):
        distance = (train ** 2).sum(axis=1) - 2 * (test @ train.T)
        order = np.argsort(distance, axis=1, kind="stable")
        return np.stack([y[order[:, :k]].mean(axis=1) for k in NEIGHBOURS])

    errors = [np.abs(predict(a, y[sites != s], b) - y[sites == s]).mean(axis=1)
              for s in np.unique(sites) for a, b in [standardise(train[sites != s], train[sites == s])]]
    return predict(*_with_targets(train, y, test))[np.mean(errors, axis=0).argmin()]


def _with_targets(train, y, test):
    train, test = standardise(train, test)
    return train, y, test


def perceptron(train: np.ndarray, y: np.ndarray, test: np.ndarray, sites: np.ndarray, seeds=(0, 1, 2)) -> np.ndarray:
    """One hidden layer of 256 units, mean of three seeds.

    For each seed the weight decay and the number of epochs come from leaving out one training site at a time; the network
    is then trained on all training sites.
    """
    out = []
    for seed in seeds:
        runs = np.array([[_train(a, y[sites != s], b, seed, decay, stop_on=y[sites == s]) for decay in WEIGHT_DECAYS]
                         for s in np.unique(sites) for a, b in [standardise(train[sites != s], train[sites == s])]])
        best = runs[:, :, 0].mean(axis=0).argmin()
        epochs = int(np.median(runs[:, best, 1]))
        out.append(_train(*_with_targets(train, y, test), seed, WEIGHT_DECAYS[best], epochs=epochs))
    return np.mean(out, axis=0)


def _train(train, y, test, seed, decay, epochs=100, stop_on=None):
    """Predictions for `test`; with `stop_on`, the lowest error on it and the epoch in which it was reached."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(train.shape[1], 256), nn.ReLU(), nn.Linear(256, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=decay)
    mean, sd = y.mean(), y.std()
    x, target, x_test = (torch.as_tensor(a, dtype=torch.float32) for a in (train, (y - mean) / sd, test))

    def predict():
        with torch.no_grad():
            return model(x_test).flatten().numpy() * sd + mean

    best = (np.inf, 0)
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(len(y)).split(128):
            loss = nn.functional.mse_loss(model(x[batch]).flatten(), target[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if stop_on is not None:
            best = min(best, (float(np.abs(predict() - stop_on).mean()), epoch))
            if epoch - best[1] >= 8:
                break
    return predict() if stop_on is None else best


def logistic(train: np.ndarray, y: np.ndarray, test: np.ndarray, sites: np.ndarray | None = None) -> np.ndarray:
    """Probability of class 1 from logistic regression. The penalty is chosen by five-fold cross-validation."""
    if np.bincount(y, minlength=2).min() < 5:
        raise ValueError("fewer than five training scans in one of the two classes")
    train, test = standardise(train, test)
    model = LogisticRegressionCV(Cs=np.logspace(-3, 2, 11), cv=5, scoring="roc_auc", max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(train, y).predict_proba(test)[:, 1]


AGE_PROBES = {"ridge": ridge, "neighbours": neighbours, "perceptron": perceptron}


def leave_one_site_out(probe, x: np.ndarray, y: np.ndarray, sites: np.ndarray, institutions: np.ndarray | None = None) -> np.ndarray:
    """Predictions for every scan from a probe fitted on the other sites, or, with `institutions`, on the sites of other institutions."""
    owners = sites if institutions is None else institutions
    out = np.empty(len(y))
    for site in np.unique(sites):
        test = sites == site
        train = owners != owners[test][0]
        if not train.any():
            raise ValueError(f"no site is left to fit the probe for {site}")
        out[test] = probe(x[train], y[train], x[test], sites[train])
    return out


def moved(x: np.ndarray, y: np.ndarray, sites: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Predictions for another cohort without refitting: mean of the ridge probes that each leave out one site."""
    return np.mean([ridge(x[sites != s], y[sites != s], new) for s in np.unique(sites)], axis=0)


def site_decodability(x: np.ndarray, sites: np.ndarray, seed: int = 42) -> float:
    """How well a linear probe names the site of a scan: one-against-rest AUC, five folds, mean over the sites."""
    names, y = np.unique(sites, return_inverse=True)

    def auc(y, p):
        return roc_auc_score(y, p[:, 1]) if len(names) == 2 else roc_auc_score(y, p, multi_class="ovr", average="macro")

    def fit(c, x, y, final=False):
        return LogisticRegression(C=c, class_weight="balanced", max_iter=500 if final else 300, tol=1e-4 if final else 1e-3).fit(x, y)

    out = np.zeros((len(y), len(names)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
            a, b = _principal_axes(x[train], x[test])
            best = -1.0
            folds = StratifiedKFold(min(3, max(2, np.bincount(y[train]).min())), shuffle=True, random_state=seed + 1)
            for c in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
                inner = np.zeros((len(train), len(names)))
                for i, j in folds.split(a, y[train]):
                    inner[j] = fit(c, a[i], y[train][i]).predict_proba(a[j])
                if (score := auc(y[train], inner)) > best:
                    best, chosen = score, c
            out[test] = fit(chosen, a, y[train], final=True).predict_proba(b)
    return float(auc(y, out))


def _principal_axes(train: np.ndarray, test: np.ndarray, most: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Standardised features, rotated to their leading axes if there are more than `most` channels."""
    scaler = StandardScaler().fit(train)
    train, test = scaler.transform(train), scaler.transform(test)
    if train.shape[1] <= most:
        return train, test
    values, vectors = np.linalg.eigh(train @ train.T)
    order = values.argsort()[::-1][:min(most, len(train) - 1)]
    axes = train.T @ vectors[:, order] / np.sqrt(np.maximum(values[order], 1e-12))
    return train @ axes, test @ axes
