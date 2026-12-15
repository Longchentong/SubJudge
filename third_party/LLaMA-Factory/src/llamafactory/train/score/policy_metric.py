# Added by the SubJudge authors in 2026 for the score stage. Distributed under the Apache License,
# Version 2.0, with the rest of this directory (see LICENSE).

"""Whole-validation, within-Policy metrics for conditional severity models."""

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import kendalltau, spearmanr

from ...extras.misc import numpify


@dataclass
class ComputePolicyPairwiseMetrics:
    """Accumulate raw rows so minibatch boundaries cannot change the metric.

    ``accuracy`` is the equal-Policy mean, preserving the existing checkpoint
    selector's primary metric name. ``bt_loss`` supplies its secondary metric.
    Equal teacher scores are excluded; equal model scores do not count as a win.
    """

    beta: float = 1.0
    margin: float = 0.0
    l2_weight: float = 0.001
    score_center: float = 4.5
    chunks: list = field(default_factory=list, init=False)

    def __call__(self, eval_preds, compute_result: bool = True):
        if len(eval_preds.predictions) != 3:
            raise ValueError("Policy metrics expect predicted scores, teacher scores, and policy IDs.")
        chunk = tuple(numpify(value).reshape(-1) for value in eval_preds.predictions)
        if len({len(value) for value in chunk}) != 1:
            raise ValueError("Policy metric arrays must have equal lengths.")
        self.chunks.append(chunk)
        if not compute_result:
            return None
        prediction, teacher, policies = [np.concatenate([part[index] for part in self.chunks]) for index in range(3)]
        self.chunks.clear()
        if not np.isfinite(prediction).all() or not np.isfinite(teacher).all():
            raise ValueError("Policy metric scores must be finite.")
        result = {}
        summaries = []
        for policy in sorted(set(policies.tolist())):
            pred = prediction[policies == policy].astype(np.float64)
            gt = teacher[policies == policy].astype(np.float64)
            if len(pred) < 2:
                raise ValueError(f"Policy {policy} needs at least two evaluation rows.")
            pred_diff = pred[:, None] - pred[None, :]
            valid = (gt[:, None] - gt[None, :]) > self.margin
            if not valid.any():
                raise ValueError(f"Policy {policy} has no strictly ordered teacher pair.")
            constant_pred = bool(np.all(pred == pred[0]))
            scores = {
                "accuracy": float((pred_diff[valid] > 0).mean()),
                "spearman": 0.0 if constant_pred else float(spearmanr(pred, gt).statistic),
                "kendall": 0.0 if constant_pred else float(kendalltau(pred, gt).statistic),
                "bt_loss": float(np.logaddexp(0.0, -self.beta * pred_diff[valid]).mean()),
            }
            scores["bt_loss"] += self.l2_weight * float(np.square(pred - self.score_center).mean())
            result.update({f"p{int(policy)}_{key}": value for key, value in scores.items()})
            result[f"p{int(policy)}_rows"] = int(len(pred))
            result[f"p{int(policy)}_pairs"] = int(valid.sum())
            summaries.append(scores)
        for key in ("accuracy", "spearman", "kendall", "bt_loss"):
            result[key] = float(np.mean([scores[key] for scores in summaries]))
        result["policy_count"] = len(summaries)
        return result
