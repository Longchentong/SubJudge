"""Calibrate discrete ratings on development data and apply the risk threshold."""

from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def split_by_person_seeded(rows: list, seed: int, frac: float = 0.5):
    """Stratified split within each person (or whole-person fallback when a person has <2 rows)."""
    by_p = defaultdict(list)
    for i, row in enumerate(rows):
        by_p[row["annotator_id"]].append(i)
    rng = np.random.default_rng(seed)
    fi, ti = [], []
    singletons = []
    for pid in sorted(by_p):
        idxs = list(by_p[pid])
        if len(idxs) < 2:
            singletons.extend(idxs)
            continue
        rng.shuffle(idxs)
        k = max(1, int(round(len(idxs) * frac)))
        k = min(k, len(idxs) - 1)
        fi.extend(idxs[:k])
        ti.extend(idxs[k:])
    if singletons:
        rng.shuffle(singletons)
        k = len(singletons) // 2
        fi.extend(singletons[:k])
        ti.extend(singletons[k:])
    return np.array(fi, dtype=np.int64), np.array(ti, dtype=np.int64)


def mapping(x, y, levels, kind):
    idx = x.argsort()
    s = x[idx]
    if kind == "histogram":
        n = np.searchsorted(np.sort(y), levels[:-1], side="right")
    else:
        ends = np.r_[True, s[:-1] < s[1:], True]
        change = np.where(y[idx, None] <= levels[:-1], -1, 1)
        cost = np.vstack([np.zeros(len(levels) - 1, int), np.cumsum(change, axis=0)])
        cost[~ends] = len(x) + 1
        n = len(x) - cost[::-1].argmin(0)
    assert np.all(np.diff(n) >= 0)
    return np.r_[-1e9, (s[:-1] + s[1:]) / 2, 1e9][n].tolist()


def fit_map(x, y, rows, levels):
    fams = ["histogram", "mae_dp"]
    cv = {k: [] for k in fams}
    for seed in range(5):
        tr, va = split_by_person_seeded(rows, seed)
        for k in fams:
            ct = mapping(x[tr], y[tr], levels, k)
            pred = levels[np.searchsorted(ct, x[va], side="left")]
            cv[k].append(float(abs(y[va] - pred).mean()))
    best = min(fams, key=lambda k: round(np.mean(cv[k]), 14))
    return dict(family=best, cv=cv, cuts=mapping(x, y, levels, best))


def fitord(x, y, levels):
    t = (y[:, None] > levels[:-1]).astype(float)
    n = t.sum(0)
    sx = (x[:, None] * t).sum()

    def obj(v):
        a, b = v[:-1], v[-1]
        z = a + b * x[:, None]
        p = expit(z)
        val = (
            np.logaddexp(0, z).sum()
            - n @ a
            - sx * b
            + np.logaddexp(0, a).sum()
            - 0.5 * a.sum()
            + 0.5 * b * b
        )
        grad = np.r_[p.sum(0) - n + expit(a) - 0.5, x @ p.sum(1) - sx + b]
        return val, grad

    start = np.r_[logit((n + 0.5) / (len(y) + 1)), 1.0]
    r = minimize(
        obj,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * len(n) + [(0.0, None)],
        options=dict(ftol=1e-11, maxiter=150 if len(n) == 6 else 1500),
    )
    if not r.success or np.any(np.diff(r.x[:-1]) > 1e-6):
        raise ValueError(r.message)
    return r.x.tolist()


def fit(X, y, rows, levels, weight=0.75):
    mean = X.mean(0)
    sd = X.std(0)
    assert (sd > 0).all() and np.isin(y, levels).all()
    v = (X - mean) / sd
    return dict(
        mean=mean.tolist(),
        sd=sd.tolist(),
        levels=levels.tolist(),
        weight=weight,
        margin=0.10,
        direct=fit_map(X[:, 0], y, rows, levels),
        logit=fitord((1 - weight) * v[:, 0] + weight * v[:, 1], y, levels),
    )


def apply(X, p):
    levels = np.array(p["levels"])
    w = p["weight"]
    v = (X - p["mean"]) / p["sd"]
    idx = np.searchsorted(p["direct"]["cuts"], X[:, 0], side="left")
    mix = (1 - w) * v[:, 0] + w * v[:, 1]
    b = p["logit"]
    gt = expit(mix[:, None] * b[-1] + b[:-1])
    prob = -np.diff(np.column_stack([np.ones(len(X)), gt, np.zeros(len(X))]), axis=1)
    assert prob.min() > -1e-6
    np.testing.assert_allclose(prob.sum(1), 1, atol=1e-12)
    risk = prob @ abs(np.subtract.outer(levels, levels))
    best = risk.argmin(1)
    gain = risk[np.arange(len(X)), idx] - risk.min(1)
    return np.where(gain > p["margin"], levels[best], levels[idx])
