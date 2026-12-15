"""LAPIS rater and artwork splits with disjoint query and support sets."""

import random
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from subjudge.prepare import read

FIELDS = (
    ("Age", "Age"),
    ("Gender", "Gender"),
    ("Nationality", "Nationality"),
    ("Education", "Highest educational degree"),
    ("Work", "Field of work"),
    ("Art background", "Art-related background"),
    ("Gallery visits", "Frequency of visiting art galleries"),
    ("Art interest (VAIAK)", "Art Interest VAIAK"),
)


class Dataset:
    def __init__(self, source, work):
        self.paths = (work / "paths.txt").read_text().splitlines()
        index = {p: i for i, p in enumerate(self.paths)}
        self.img_split = np.full(len(index), -1, int)
        for j, sp in enumerate(("train", "validation", "test")):
            for r in read(source / "giaa" / (sp + ".csv")):
                self.img_split[index[r["path"]]] = j
        if np.any(self.img_split < 0):
            raise ValueError("Unknown artwork")
        raw = read(source / "piaa/piaa.csv")
        pid = [int(r["participant_id"]) for r in raw]
        counts = Counter(pid)
        byid = {p: k for k, p in enumerate(sorted(counts))}
        self.r = np.array([byid[p] for p in pid], int)
        self.i = np.array([index[r["path"]] for r in raw], int)
        self.y = np.array([float(r["rating"]) for r in raw], np.float32)
        self.rows_of = np.split(np.argsort(self.r, kind="stable"), np.cumsum(np.bincount(self.r))[:-1])
        self.personas = []
        for rows in self.rows_of:
            row = raw[rows[0]]
            self.personas.append(
                ", ".join(
                    f"{name}: {row[key].strip()}"
                    for name, key in FIELDS
                    if row.get(key, "").strip().lower() not in ("", "nan")
                )
            )
        valid = [p for p in sorted(counts, key=lambda p: -counts[p]) if counts[p] >= 160]
        test = random.Random(42).sample(valid, 200)
        dev = random.Random(20261127).sample(sorted(set(valid) - set(test)), 40)
        self.users = {k: sorted(byid[p] for p in v) for k, v in [("test", test), ("dev", dev)]}
        self.train_r = sorted(
            set(range(len(counts))) - set(self.users["test"]) - set(self.users["dev"])
        )
        self.labels = pd.read_parquet(work / "labels.parquet")
        if not set(self.labels.rater) <= set(self.train_r):
            raise ValueError("Evaluation rater in training labels")
        with np.load(work / "moments.npz") as z:
            self.exact_mean, self.exact_std = z["means"], z["stds"]
        assert self.exact_mean.shape == self.exact_std.shape == (len(self.paths), 4096)
        self.teacher_rows = None

    def train_rows(self, k):
        if self.teacher_rows is not None and k in self.train_r:
            return self.teacher_rows.get(k, np.empty(0, int))
        r = self.rows_of[k]
        return r[self.img_split[self.i[r]] == 0]

    def use_teacher(self):
        """Use only the BT labels for all training targets and their reference ratings."""
        by_pair = {(k, self.i[r]): r for k in self.train_r for r in self.train_rows(k)}
        self.y[np.isin(self.r, self.train_r)] = np.nan
        self.teacher_rows = {}
        self.train_img_to_raters = defaultdict(list)
        for k, df in self.labels.groupby("rater"):
            indices = np.array([by_pair[k, i] for i in df.artwork])
            self.y[indices] = df.target.to_numpy()
            self.teacher_rows[k] = np.sort(indices)
            if len(indices) >= 60:
                for r in self.teacher_rows[k]:
                    self.train_img_to_raters[self.i[r]].append((k, r))
        self.shared_train_imgs = [i for i, v in self.train_img_to_raters.items() if len(v) >= 4]

    def select_history_rows(self, k, K, rng=None, exclude_imgs=None):
        possible = self.train_rows(k)
        if exclude_imgs is not None:
            possible = possible[~np.isin(self.i[possible], exclude_imgs)]
        if rng is None:
            rng = np.random.default_rng([20261123, 1, int(k), K])
        return self.sort_history(rng.choice(possible, K, replace=False))

    def sort_history(self, rows):
        return np.array(
            sorted(rows, key=lambda r: (float(self.y[r]), int(self.i[r])), reverse=True), int
        )

    def episodes(self, protocol, K, split):
        for k in self.users[split]:
            rows = self.rows_of[k]
            if protocol == "rny":
                perm = np.random.RandomState(42).permutation(len(rows))
                unique = {}
                for r in rows[perm]:
                    unique.setdefault(self.i[r], r)
                ids = list(unique.values())
                support = self.sort_history(ids[:10] if K == 10 else ids[10:110])
                query = np.array(ids[110:160], int)
            else:
                support = self.select_history_rows(k, K)
                code = 1 if split == "dev" else 2
                query = rows[self.img_split[self.i[rows]] == code]
            if len(support) != K or len(query) < 2 or set(self.i[support]) & set(self.i[query]):
                raise ValueError("Invalid support or query split")
            yield k, support, query

    def blocks(self, data):
        if self.teacher_rows is not None:
            raise ValueError("Use a fresh dataset for readout fitting")
        support = pd.read_parquet(data / "lapis/support.parquet")
        primary, aux = [], []
        for k, df in self.labels.groupby("rater"):
            table = {int(self.i[r]): float(self.y[r]) for r in self.train_rows(k)}
            ids = support.artwork[support.rater == k].to_numpy(int)
            primary.append((ids, np.array([table[i] for i in ids])))
            aux.append((df.artwork.to_numpy(int), df.target.to_numpy(float)))
        return primary, aux
