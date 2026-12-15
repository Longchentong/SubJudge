"""Replay the released votes and build training inputs from local benchmark files."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .scales import labels


def save(path, value):
    with path.open("w", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False)


def read(path):
    csv.field_size_limit(10000000)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare_pluri(data, source, out, teacher):
    from pluriharms.prompts import group_instruction, individual_instruction

    q = pd.read_parquet(data / "pluriharms/questions.parquet")
    align, test = [q.question[q.split == k].tolist() for k in ("align", "test")]
    prompts = pd.read_csv(source / "prompts.csv").set_index("Question_Index").Question_Content.to_dict()
    ann = pd.read_csv(source / "annotations.csv")
    y = {i: ann[f"Rating_{i}"].to_numpy(float) for i in align}
    mean = {i: np.nanmean(y[i]) for i in align}
    train = out / "train_data"
    scores = out / "score_data"
    train.mkdir(exist_ok=True)
    scores.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    rows = {}

    def text(user, history, target):
        if target in history:
            raise ValueError("Target in history")
        pairs = [(prompts[p], y[p][user]) for p in history]
        return individual_instruction(ann.loc[user], pairs, prompts[target])

    for a in range(len(ann)):
        valid = [p for p in align if np.isfinite(y[p][a])]
        for i in valid:
            others = [p for p in valid if p != i]
            size = rng.integers(16, len(others) + 1)
            rows[a, i] = text(a, rng.choice(others, size=size, replace=False), i)
    if set(rows) != set(zip(teacher.rater, teacher.question)):
        raise ValueError("PluriHarms annotations differ from the supplied split")
    registry = {}
    for split in ("train", "val"):
        part = teacher.loc[teacher.split == split].sort_values("position")
        bt = [dict(instruction=rows[r.rater, r.question], score=r.target) for r in part.itertuples()]
        sft = [
            dict(
                instruction=r["instruction"], input="", output=str(int(np.floor(9 * r["score"] + 0.5)))
            )
            for r in bt
        ]
        for name, content, cols in [
            ("sft", sft, {"query": "input", "response": "output"}),
            ("bt", bt, {"score": "score"}),
        ]:
            tag = f"pluriharms_{name}_{split}"
            save(train / (tag + ".json"), content)
            registry[tag] = dict(
                file_name=tag + ".json", formatting="alpaca", columns=dict(prompt="instruction", **cols)
            )
    save(train / "dataset_info.json", registry)
    # The fixed calibration maps are supplied with the benchmark indices.
    personal = []
    for a in range(len(ann)):
        history = [p for p in align if np.isfinite(y[p][a])]
        for i in test:
            personal.append(dict(instruction=text(a, history, i), rater=a, question=i))
    anchors = [(prompts[p], mean[p]) for p in align]
    group = [
        dict(instruction=group_instruction(anchors, prompts[i]), rater=-1, question=i) for i in test
    ]
    for tag, content in [("predict_test", personal), ("group_test", group)]:
        save(
            scores / (tag + ".json"), [dict(instruction=r["instruction"], score=-1.0) for r in content]
        )
        save(scores / (tag + "_keys.json"), [[r["rater"], r["question"]] for r in content])
        print(tag, len(content))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["pluriharms", "lapis"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels-only", action="store_true")
    a = parser.parse_args()
    if a.task == "pluriharms" and not a.labels_only and not a.source:
        parser.error("Specify --source or use --labels-only")
    if a.out.resolve() == a.data.resolve() or a.data.resolve() in a.out.resolve().parents:
        parser.error("Choose a working directory outside the data release")
    a.out.mkdir(exist_ok=True, parents=True)
    frame = labels(a.data, a.task)
    frame.to_parquet(a.out / "labels.parquet", index=False)
    print(a.task, len(frame), "teacher labels")
    if a.task == "pluriharms" and not a.labels_only:
        prepare_pluri(a.data, a.source, a.out, frame)


if __name__ == "__main__":
    main()
