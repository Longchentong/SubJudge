"""Fit the visual readout and evaluate both LAPIS protocols at K=10 and K=100."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from subjudge import calibration as C
from subjudge import visual as V

from .data import Dataset


def protocol(ds, prior, phi, work, name, K, weight):
    tag = f"{name}_{K}"
    for split in ("dev", "test"):
        support = []
        targets = []
        enhanced = []
        users = []
        query = []
        for u, s, q in ds.episodes(name, K, split):
            support.append(s)
            query.extend(q)
            users.extend([u] * len(q))
            targets.extend(ds.y[q])
            enhanced.append(V.predict(prior, phi, ds.i[s], ds.y[s], ds.i[q]))
        with np.load(work / f"{tag}_{split}.npz") as d:
            np.testing.assert_array_equal(d["support"], support)
            np.testing.assert_array_equal(d["query"], query)
            x = np.column_stack((d["direct"], np.concatenate(enhanced)))
        y = np.asarray(targets, float)
        if split == "dev":
            params = C.fit(x, y, [{"annotator_id": u} for u in users], np.arange(101), weight)
            continue
        pred = C.apply(x, params)
        np.save(work / f"{tag}_ratings.npy", pred)
        groups = np.split(np.arange(len(y)), np.cumsum([len(t) for t in enhanced])[:-1])
        rho = np.array([spearmanr(y[g], pred[g]).statistic for g in groups])
        if not np.isfinite(rho).all():
            raise ValueError("Undefined per-rater correlation")
        return float(rho.mean())


def evaluate(source, work, data):
    ds = Dataset(source, work)
    main, aux = ds.blocks(data)
    phi, blocks = V.features(
        np.load(work / "hidden.npy"), ds.exact_std, ds.exact_mean, ds.img_split == 0, main, aux
    )
    stat = V.fit_prior(phi, blocks, 800.0)
    result = {}
    for k, gamma, nu, weight in [(10, 0.1, 0.5, 0.75), (100, 0.5, 0.2, 0.75)]:
        prior = V.prior(stat, gamma, nu)
        for name in ("rny", "giaa"):
            result[f"{name}_{k}"] = protocol(ds, prior, phi, work, name, k, weight)
    result["mean"] = float(np.mean(list(result.values())))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "work", "data"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    print(json.dumps(evaluate(a.source, a.work, a.data), indent=2))
