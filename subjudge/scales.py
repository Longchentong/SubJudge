"""Construct teacher scores from comparison outcomes in canonical pair order."""

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize

PLURIHARMS = ["kimik3", "gpt56terra", "gpt55", "gpt54", "gemini35flash"]


def elo(n, left, right, outcome):
    ratings = [1500.0] * n
    for a, b, v in zip(left.tolist(), right.tolist(), outcome.tolist(), strict=True):
        expected = 1 / (1 + 10 ** ((ratings[b] - ratings[a]) / 400.0))
        delta = 32 * ((1 + v) / 2 - expected)
        ratings[a] += delta
        ratings[b] -= delta
    return np.asarray(ratings)


def bradley_terry(n, left, right, outcome):
    target = (1.0 + outcome) / 2

    def objective(x):
        diff = np.clip(x[left] - x[right], -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-diff))
        loss = -np.sum(target * np.log(p + 1e-12) + (1 - target) * np.log(1.0 - p + 1e-12))
        grad = 0.02 * x
        np.add.at(grad, left, p - target)
        np.add.at(grad, right, target - p)
        return loss + 0.01 * np.sum(x**2), grad

    res = minimize(objective, np.zeros(n), jac=True, method="L-BFGS-B")
    if not res.success:
        raise ValueError(res.message)
    return 1000.0 + (400.0 / math.log(10.0)) * (res.x - res.x.mean())


def normalize(x):
    if not np.ptp(x) > 0:
        raise ValueError("Constant teacher scale")
    return (x - x.min()) / np.ptp(x)


def labels(data, task):
    """Compute a training target for each rater–item pair."""
    base = data / task
    cells = pd.read_parquet(base / "cells.parquet").sort_values("cell").reset_index(drop=True)
    pairs = pd.read_parquet(base / "votes.parquet").sort_values("pair")
    for ids in (cells.cell, pairs.pair):
        if not np.array_equal(ids, np.arange(len(ids))):
            raise ValueError("Expected dense cell and pair indices")
    left, right = [pairs[k].to_numpy(np.int64) for k in ("left", "right")]
    n = len(cells)
    if min(left.min(), right.min()) < 0 or max(left.max(), right.max()) >= n or np.any(left == right):
        raise ValueError("Invalid comparison edges")

    def vote(keys):
        if not keys or len(keys) != len(set(keys)):
            raise ValueError("Choose distinct judges")
        values = pairs[keys].to_numpy()
        if not np.isin(values, [-1, 0, 1]).all():
            raise ValueError("Invalid vote")
        return np.sign(values.sum(1))

    if task == "lapis":
        rating = bradley_terry(n, left, right, vote(["gpt61sol"]))
        low, high = np.percentile(rating, [1, 99])
        score = np.clip(100 * (rating - low) / (high - low), 0, 100)
        cells["target"] = [round(float(v), 2) for v in score]
    elif task == "pluriharms":
        x = elo(n, left, right, vote(PLURIHARMS))
        cells["target"] = np.round(normalize(np.round(x, 4)), 9)
    else:
        raise ValueError(task)
    return cells.reset_index(drop=True)
