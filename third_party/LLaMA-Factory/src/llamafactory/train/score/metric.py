# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Added by the SubJudge authors in 2026: the score stage, adapted from the reward-model stage of LLaMA-Factory.

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ...extras.misc import numpify


if TYPE_CHECKING:
    from transformers import EvalPrediction


@dataclass
class ComputePairwiseAccuracy:
    r"""Compute batch-wise pairwise ranking accuracy and support `batch_eval_metrics`.

    For every pair with distinct ground-truth scores, the prediction is correct when the predicted score
    ordering agrees with the ground-truth ordering.
    """

    def _dump(self) -> dict[str, float] | None:
        result = None
        if hasattr(self, "score_dict"):
            result = {k: float(np.mean(v)) for k, v in self.score_dict.items() if len(v) > 0}

        self.score_dict = {"accuracy": []}
        return result

    def __post_init__(self):
        self._dump()

    def __call__(self, eval_preds: "EvalPrediction", compute_result: bool = True) -> dict[str, float] | None:
        pred_scores = numpify(eval_preds.predictions[0]).reshape(-1)
        gt_scores = numpify(eval_preds.predictions[1]).reshape(-1)

        pred_diff = pred_scores[:, None] - pred_scores[None, :]
        gt_diff = gt_scores[:, None] - gt_scores[None, :]
        valid = gt_diff > 0  # only count ordered pairs once (i preferred over j)
        if valid.any():
            correct = (pred_diff[valid] > 0).astype(np.float32)
            self.score_dict["accuracy"].extend(correct.tolist())

        if compute_result:
            return self._dump()
