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

import json
import os
from typing import TYPE_CHECKING, Union

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.nn.functional import all_gather as differentiable_all_gather

from ...extras import logging
from ..callbacks import FixValueHeadModelCallback
from ..rm.trainer import PairwiseTrainer
from .policy_batch import PolicyBatchSampler


if TYPE_CHECKING:
    from transformers import PreTrainedModel
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments


logger = logging.get_logger(__name__)


def validate_bt_group_size(group_size: int, world_size: int) -> None:
    r"""Validate the number of ranks participating in one Matrix-BT comparison group."""
    if group_size < 1:
        raise ValueError("Matrix-BT group size must be greater than or equal to 1.")
    if group_size > world_size:
        raise ValueError(f"Matrix-BT group size {group_size} exceeds distributed world size {world_size}.")
    if world_size % group_size != 0:
        raise ValueError(
            f"Distributed world size {world_size} must be divisible by Matrix-BT group size {group_size}."
        )


def gather_1d_tensor_without_grad(tensor: "torch.Tensor", group) -> "torch.Tensor":
    r"""Gather equally sized rank-local labels or IDs without adding them to autograd."""
    if tensor.ndim != 1:
        raise ValueError(f"Distributed Matrix-BT metadata must be one-dimensional, got {tuple(tensor.shape)}")
    group_size = dist.get_world_size(group=group)
    gathered = [torch.empty_like(tensor) for _ in range(group_size)]
    dist.all_gather(gathered, tensor.contiguous(), group=group)
    return torch.cat(gathered, dim=0)


def truncate_digit_probabilities(
    probabilities: "torch.Tensor",
    top_k: int | None = None,
    top_p: float | None = None,
) -> "torch.Tensor":
    r"""Filter a 0-9 distribution and renormalize the retained mass to one.

    Top-p keeps the shortest descending-probability prefix whose cumulative
    probability strictly exceeds ``top_p``. The token that crosses the
    threshold is therefore retained, matching nucleus-sampling semantics.
    """
    if probabilities.ndim < 1 or probabilities.size(-1) != 10:
        raise ValueError(f"Digit probabilities must have a final dimension of 10, got {tuple(probabilities.shape)}")
    if top_k is not None and not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10.")
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in the interval (0, 1].")
    if top_k is not None and top_p is not None:
        raise ValueError("top_k and top_p are mutually exclusive.")
    if top_k is None and top_p is None:
        return probabilities

    keep_mask = torch.zeros_like(probabilities, dtype=torch.bool)
    if top_k is not None:
        top_indexes = torch.topk(probabilities, k=top_k, dim=-1).indices
        keep_mask.scatter_(dim=-1, index=top_indexes, value=True)
    else:
        sorted_probabilities, sorted_indexes = torch.sort(probabilities, dim=-1, descending=True)
        cumulative_before = sorted_probabilities.cumsum(dim=-1) - sorted_probabilities
        # <= ensures that an exact cumulative hit still keeps one more token,
        # so the retained mass is strictly greater than the requested p.
        sorted_keep = cumulative_before <= top_p
        keep_mask.scatter_(dim=-1, index=sorted_indexes, src=sorted_keep)

    retained = probabilities * keep_mask.to(probabilities.dtype)
    normalizer = retained.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(retained.dtype).tiny)
    return retained / normalizer


def conditional_digit_scores(
    logits: "torch.Tensor",
    digit_token_ids: list[int],
    top_k: int | None = None,
    top_p: float | None = None,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    r"""Turn the final-token LM logits into differentiable 0-9 scores.

    The conditional distribution is normalized only across the ten single-token
    ASCII digits. Its expectation is used consistently by Matrix-BT training,
    evaluation, and inference. Training uses a zero-centered copy for the L2
    regularizer; predictions remain on the human-readable 0-9 scale.
    """
    if logits.ndim != 3 or logits.size(1) != 1:
        raise ValueError(f"LM-head score mode expects final-token logits shaped (B, 1, V), got {tuple(logits.shape)}")
    if len(digit_token_ids) != 10 or len(set(digit_token_ids)) != 10:
        raise ValueError("LM-head score mode requires ten distinct token IDs for ASCII digits 0-9.")

    digit_indexes = torch.tensor(digit_token_ids, dtype=torch.long, device=logits.device)
    digit_logits = logits[:, -1, :].index_select(dim=-1, index=digit_indexes).float()
    digit_probabilities = truncate_digit_probabilities(
        torch.softmax(digit_logits, dim=-1),
        top_k=top_k,
        top_p=top_p,
    )
    digit_values = torch.arange(10, dtype=digit_probabilities.dtype, device=digit_probabilities.device)
    # Zero-centering leaves every BT score difference unchanged and keeps the
    # optional L2 regularizer semantically aligned with the value-head branch.
    expected_digit_scores = (digit_probabilities * digit_values).sum(dim=-1)
    centered_expected_scores = expected_digit_scores - 4.5
    return centered_expected_scores, expected_digit_scores, digit_probabilities


def compute_score_objective_loss(
    scores: "torch.Tensor",
    gt: "torch.Tensor",
    *,
    objective: str,
    beta: float,
    margin: float,
    l2_weight: float,
    policy_ids: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    r"""Compute the matrix Bradley-Terry objective over all ordered pairs in the batch."""
    if objective != "matrix_bt":
        raise ValueError(f"Unsupported score objective: {objective!r}")

    score_diff = scores.unsqueeze(1) - scores.unsqueeze(0)  # (B, B): D[i, j] = s_i - s_j
    gt_diff = gt.unsqueeze(1) - gt.unsqueeze(0)  # (B, B)
    pref_mask = (gt_diff > margin).float()  # (B, B)
    if policy_ids is not None:
        if policy_ids.ndim != 1 or policy_ids.shape != gt.shape:
            raise ValueError("policy_ids must match the one-dimensional GT score tensor.")
        pref_mask = pref_mask * (policy_ids[:, None] == policy_ids[None, :]).to(pref_mask.dtype)
    denominator = pref_mask.sum().clamp_min(1.0)
    loss = -(pref_mask * F.logsigmoid(beta * score_diff)).sum() / denominator
    if l2_weight > 0.0:
        loss = loss + l2_weight * scores.pow(2).mean()
    return loss


def get_output_embeddings_from_wrapped_model(model: "PreTrainedModel") -> "torch.nn.Module":
    r"""Return the LM head from either a raw model or a distributed engine wrapper."""
    current_model = model
    visited: set[int] = set()
    while not callable(getattr(current_model, "get_output_embeddings", None)):
        model_id = id(current_model)
        if model_id in visited or not hasattr(current_model, "module"):
            raise AttributeError(f"{type(model).__name__} does not expose get_output_embeddings through .module")
        visited.add(model_id)
        current_model = current_model.module

    output_embeddings = current_model.get_output_embeddings()
    if output_embeddings is None:
        raise ValueError(f"{type(current_model).__name__}.get_output_embeddings() returned None")
    return output_embeddings


class MatrixBTTrainer(PairwiseTrainer):
    r"""Trainer for batch-wise (matrix) Bradley-Terry score learning.

    Each example produces one scalar score. The batch scores form an N x N difference matrix and the
    Bradley-Terry loss `-log sigmoid(beta * (s_i - s_j))` is applied wherever the ground-truth score of
    `i` exceeds that of `j`. With `score_head_type=lm_head` the scalar is the conditional expectation over
    the ASCII digit tokens 0-9 at the final prompt position.
    """

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor,
        digit_token_ids: list[int] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(finetuning_args=finetuning_args, processor=processor, **kwargs)
        self.beta = finetuning_args.score_beta
        self.margin = finetuning_args.score_margin
        self.l2_weight = finetuning_args.score_l2_weight
        self.score_head_type = finetuning_args.score_head_type
        self.score_objective = finetuning_args.score_objective
        self.score_digit_top_k = finetuning_args.score_digit_top_k
        self.score_digit_top_p = finetuning_args.score_digit_top_p
        self.score_bt_group_size = finetuning_args.score_bt_group_size
        self.score_group_by_policy = finetuning_args.score_group_by_policy
        if self.score_group_by_policy:
            # A causal LM's inferred `labels` field is absent in score data.
            # Keeping it here makes Trainer bypass compute_loss during eval.
            self.label_names = ["scores", "policy_ids"]
            self._signature_columns = None
            if self.args.dataloader_drop_last:
                raise ValueError("Policy batches require dataloader_drop_last=False to preserve every sample.")
            self.accelerator.even_batches = False
            self.accelerator.dataloader_config.split_batches = False
            self.accelerator.dataloader_config.dispatch_batches = False
        self.score_bt_group = None
        self.digit_token_ids = digit_token_ids
        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        validate_bt_group_size(self.score_bt_group_size, world_size)
        if self.score_bt_group_size > 1:
            self.score_bt_group, _ = dist.new_subgroups(
                group_size=self.score_bt_group_size,
                group_desc=f"matrix_bt_group_size_{self.score_bt_group_size}",
            )
        logger.info_rank0(
            "Matrix-BT comparison layout: local_batch=%s, rank_group_size=%s, effective_bt_batch=%s, "
            "world_size=%s",
            self.args.per_device_train_batch_size,
            self.score_bt_group_size,
            self.args.per_device_train_batch_size * self.score_bt_group_size,
            world_size,
        )
        if self.score_head_type == "lm_head":
            if self.digit_token_ids is None:
                raise ValueError("LM-head score mode requires digit_token_ids.")
            # PairwiseTrainer installs this callback for RM/value-head jobs. A
            # plain causal LM checkpoint must keep the normal Trainer save path.
            self.remove_callback(FixValueHeadModelCallback)

    def _prepare_inputs(self, inputs):
        # DeepSpeed normally converts float input fields to BF16, which can
        # erase small Elo differences. Preserve full-precision supervision for
        # the Policy-aware path while retaining the historical default path.
        source_scores = inputs.get("scores") if self.score_group_by_policy else None
        prepared = super()._prepare_inputs(inputs)
        if source_scores is not None:
            prepared["scores"] = source_scores.to(device=self.args.device, dtype=torch.float32)
        return prepared

    def _policy_dataloader(self, dataset, batch_size: int, shuffle: bool):
        if dataset is None or "policy_ids" not in getattr(dataset, "column_names", []):
            raise ValueError("Policy grouping requires a preprocessed policy_ids column.")
        policy_ids = list(dataset["policy_ids"])
        if not shuffle and policy_ids != sorted(policy_ids):
            raise ValueError("Group evaluation rows by ascending policy_id to preserve prediction row order.")
        sampler = PolicyBatchSampler(
            policy_ids=policy_ids,
            local_batch_size=batch_size,
            world_size=self.accelerator.num_processes,
            seed=self.args.data_seed if self.args.data_seed is not None else self.args.seed,
            shuffle=shuffle,
        )
        dataset = self._remove_unused_columns(dataset, description="Policy score")
        loader_kwargs = {
            "batch_sampler": sampler,
            "collate_fn": self.data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
        }
        if self.args.dataloader_num_workers > 0:
            loader_kwargs["persistent_workers"] = self.args.dataloader_persistent_workers
            loader_kwargs["prefetch_factor"] = self.args.dataloader_prefetch_factor
        logger.info_rank0(
            "Policy batch layout: rows=%s, steps_per_rank=%s, local_batch_limit=%s, policies=%s",
            len(dataset), len(sampler) // self.accelerator.num_processes, batch_size, sampler.step_counts,
        )
        return self.accelerator.prepare(torch.utils.data.DataLoader(dataset, **loader_kwargs))

    def get_train_dataloader(self):
        if not self.score_group_by_policy:
            return super().get_train_dataloader()
        return self._policy_dataloader(self.train_dataset, self._train_batch_size, shuffle=True)

    def get_eval_dataloader(self, eval_dataset=None):
        if not self.score_group_by_policy:
            return super().get_eval_dataloader(eval_dataset)
        dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        if isinstance(dataset, str):
            dataset = self.eval_dataset[dataset]
        return self._policy_dataloader(dataset, self.args.eval_batch_size, shuffle=False)

    def get_test_dataloader(self, test_dataset):
        if not self.score_group_by_policy:
            return super().get_test_dataloader(test_dataset)
        return self._policy_dataloader(test_dataset, self.args.eval_batch_size, shuffle=False)

    def compute_loss(
        self, model: "PreTrainedModel", inputs: dict[str, "torch.Tensor"], return_outputs: bool = False, **kwargs
    ) -> Union["torch.Tensor", tuple["torch.Tensor", list["torch.Tensor"]]]:
        r"""Compute the matrix Bradley-Terry loss.

        Note that the first element will be removed from the output tuple.
        See: https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer.py#L3842
        """
        gt = inputs.pop("scores").float()
        policy_ids = inputs.pop("policy_ids", None)
        if self.score_group_by_policy and policy_ids is None:
            raise ValueError("Policy-aware score training requires policy_ids in every batch.")
        if self.score_head_type == "value_head":
            # logits_to_keep=1 confines the base model's lm_head to the final position. This branch
            # reads only the hidden states the value head consumes; materializing full-vocabulary
            # logits for every token would OOM on long inputs.
            _, _, values = model(
                **inputs, output_hidden_states=True, return_dict=True, use_cache=False, logits_to_keep=1
            )

            # Take the score at the last non-padding token of every example.
            last_indexes = inputs["attention_mask"].sum(dim=-1, keepdim=True) - 1  # (B, 1)
            scores = values.gather(dim=-1, index=last_indexes).squeeze(-1).float()  # (B,)
            prediction_scores = scores
        else:
            outputs = model(
                **inputs,
                return_dict=True,
                use_cache=False,
                output_hidden_states=True,
                # Avoid materializing B x L x V logits. These logits are not
                # consumed because right-padded rows have different final
                # prompt positions; the gathered hidden states below are.
                logits_to_keep=1,
            )
            last_indexes = inputs["attention_mask"].sum(dim=-1) - 1  # (B,)
            batch_indexes = torch.arange(last_indexes.size(0), device=last_indexes.device)
            final_hidden_states = outputs.hidden_states[-1][batch_indexes, last_indexes]
            output_embeddings = get_output_embeddings_from_wrapped_model(model)
            final_logits = output_embeddings(final_hidden_states.to(output_embeddings.weight.dtype)).unsqueeze(1)
            scores, prediction_scores, _ = conditional_digit_scores(
                final_logits,
                self.digit_token_ids,
                top_k=self.score_digit_top_k,
                top_p=self.score_digit_top_p,
            )

        gt = gt.to(scores.device)
        # Matrix-BT is invariant to the LM digit expectation's -4.5 centering; the centered
        # copy keeps the optional L2 regularizer aligned with the value-head branch.
        loss_scores = scores
        loss_gt = gt
        loss_policy_ids = policy_ids.to(scores.device) if self.score_group_by_policy else None
        if self.score_bt_group is not None:
            # Forward keeps only scalar scores per review on each rank, then
            # differentiably gathers those scalars. This forms a larger true
            # BT matrix without increasing transformer activation memory.
            loss_scores = torch.cat(differentiable_all_gather(scores, group=self.score_bt_group), dim=0)
            loss_gt = gather_1d_tensor_without_grad(gt, group=self.score_bt_group)
            if loss_policy_ids is not None:
                loss_policy_ids = gather_1d_tensor_without_grad(
                    loss_policy_ids, group=self.score_bt_group
                )
        loss = compute_score_objective_loss(
            loss_scores,
            loss_gt,
            objective=self.score_objective,
            beta=self.beta,
            margin=self.margin,
            l2_weight=self.l2_weight,
            policy_ids=loss_policy_ids,
        )

        if return_outputs:
            # LM-head checkpoint selection and saved predictions use the same
            # probability-weighted digit expectation used by the objective.
            if self.score_group_by_policy:
                return loss, (loss, prediction_scores, gt, policy_ids)
            return loss, (loss, prediction_scores, gt)
        else:
            return loss

    def save_predictions(self, predict_results: "PredictionOutput") -> None:
        r"""Save predicted scores together with the ground-truth scores to `output_dir`.

        Keep the historical four-decimal artifact for compatibility, and write
        a second full-precision artifact for ranking evaluation. Rounding model
        scores before computing pairwise metrics can create artificial ties.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        full_precision_file = os.path.join(self.args.output_dir, "generated_predictions_full_precision.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")
        pred_scores, gt_scores = predict_results.predictions[:2]
        policy_ids = predict_results.predictions[2] if self.score_group_by_policy else None

        rounded_rows: list[str] = []
        full_precision_rows: list[str] = []
        for row_index, (pred, gt) in enumerate(zip(pred_scores, gt_scores)):
            pred_value = float(pred)
            gt_value = float(gt)
            rounded_rows.append(json.dumps({"predict": round(pred_value, 4), "label": round(gt_value, 4)}))
            full_row = {"row_index": row_index, "predict": pred_value, "label": gt_value}
            if policy_ids is not None:
                full_row["policy_id"] = int(policy_ids[row_index])
            full_precision_rows.append(json.dumps(full_row))

        with open(output_prediction_file, "w", encoding="utf-8") as writer:
            writer.write("\n".join(rounded_rows))
        logger.info_rank0(f"Saving full-precision prediction results to {full_precision_file}")
        with open(full_precision_file, "w", encoding="utf-8") as writer:
            writer.write("\n".join(full_precision_rows))
