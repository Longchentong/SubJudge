"""PluriHarms MAE for student scores and cached API predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def harm_metrics(y, individual, group):
    def measure(p):
        err = np.abs(y - p)
        by_rater = np.nanmean(err, axis=1)
        if not np.isfinite(by_rater).all():
            raise ValueError("Empty rater")
        return dict(
            mae=float(by_rater.mean()),
            ci95_halfwidth=float(1.96 * by_rater.std(ddof=1) / np.sqrt(len(by_rater))),
            n=int(np.isfinite(err).sum()),
        )

    return dict(individual=measure(individual), aggregated=measure(group))


def harm_data(data, source):
    q = pd.read_parquet(data / "pluriharms/questions.parquet")
    test = q[q.split == "test"].question.to_list()
    ratings = pd.read_csv(source / "annotations.csv")
    y = ratings[[f"Rating_{i}" for i in test]].to_numpy(float) / 100
    return test, y


def harm_arrays(df, questions):
    people = df[df.rater >= 0].pivot(index="rater", columns="question", values="prediction")
    group = df[df.rater == -1].set_index("question").prediction
    if len(people) != 100 or len(group) != 50:
        raise ValueError("Incomplete predictions")
    return people.loc[range(100), questions].to_numpy(float), group.loc[questions].to_numpy(float)


def pluri(data, source):
    # The paper reports both Kimi modes and the thinking-enabled Qwen baseline.
    p = pd.read_parquet(data / "pluriharms/predictions.parquet")
    p = p[(p.model != "gemini35flash") & ((p.model != "qwen35_122b") | (p["mode"] == "on_force4096"))]
    test, y = harm_data(data, source)
    out = {}
    for (model, mode), df in p.groupby(["model", "mode"]):
        a, b = harm_arrays(df, test)
        out[f"{model}/{mode}"] = harm_metrics(y, a / 100, b / 100)
    return out


def evaluate_pluri(data, source, work):
    test, y = harm_data(data, source)
    maps = pd.read_parquet(data / "pluriharms/calibration.parquet")

    def project(user, x):
        knots = maps[maps.rater == user].sort_values("score")
        return np.interp(x, knots.score, knots.value)

    def results(tag):
        keys = json.loads((work / "score_data" / (tag + "_keys.json")).read_text())
        pred = [
            float(json.loads(l)["raw_score"])
            for l in (work / "preds" / ("preds_" + tag + ".jsonl")).read_text().splitlines()
        ]
        if len(keys) != len(pred) or not np.isfinite(pred).all() or min(pred) < 0 or max(pred) > 9:
            raise ValueError("Invalid predictions")
        df = pd.DataFrame(keys, columns=["rater", "question"])
        df["prediction"] = pred
        return df

    raw = pd.concat([results(k) for k in ("predict_test", "group_test")])
    a, b = harm_arrays(raw, test)
    individual = (project(-1, a) + np.array([project(u, x) for u, x in enumerate(a)])) / 2
    group = np.clip(project(-2, b), 0, 1)
    return harm_metrics(y, individual, group)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["pluriharms"])
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--student", type=Path, help="PluriHarms working directory with student predictions")
    a = p.parse_args()
    report = (
        evaluate_pluri(a.data, a.source, a.student)
        if a.student
        else pluri(a.data, a.source)
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
