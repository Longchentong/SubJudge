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

from typing import TYPE_CHECKING, Optional

from ...data import ScoreDataCollatorWithPadding, get_dataset, get_template_and_fix_tokenizer
from ...extras.ploting import plot_loss
from ...model import load_model, load_tokenizer
from ..callbacks import fix_valuehead_checkpoint
from ..trainer_utils import create_modelcard_and_push
from .metric import ComputePairwiseAccuracy
from .policy_metric import ComputePolicyPairwiseMetrics
from .trainer import MatrixBTTrainer


if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, ModelArguments


def run_score(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    dataset_module = get_dataset(template, model_args, data_args, training_args, stage="score", **tokenizer_module)
    use_value_head = finetuning_args.score_head_type == "value_head"
    digit_token_ids = None
    if not use_value_head:
        digit_token_ids = []
        for digit in range(10):
            token_ids = tokenizer.encode(str(digit), add_special_tokens=False)
            if len(token_ids) != 1:
                raise ValueError(f"LM-head score mode requires digit {digit} to be one token, found {token_ids}.")
            digit_token_ids.append(token_ids[0])

    model = load_model(
        tokenizer,
        model_args,
        finetuning_args,
        training_args.do_train,
        add_valuehead=use_value_head,
    )
    data_collator = ScoreDataCollatorWithPadding(
        template=template, model=model, pad_to_multiple_of=8, **tokenizer_module
    )

    # Initialize our Trainer
    # A pure prediction dataset may deliberately carry one constant placeholder label
    # (for example, -1 when human targets are kept in a post-inference sidecar).  In that
    # case there is no teacher ordering to score.  Keep metrics enabled for training and
    # explicit evaluation, but let predict-only runs save scalar scores without requiring
    # synthetic or leaked labels.
    compute_metrics = None
    if training_args.do_train or training_args.do_eval:
        compute_metrics = (
            ComputePolicyPairwiseMetrics(
                beta=finetuning_args.score_beta,
                margin=finetuning_args.score_margin,
                l2_weight=finetuning_args.score_l2_weight,
                score_center=4.5 if not use_value_head else 0.0,
            )
            if finetuning_args.score_group_by_policy
            else ComputePairwiseAccuracy()
        )

    trainer = MatrixBTTrainer(
        model=model,
        args=training_args,
        finetuning_args=finetuning_args,
        digit_token_ids=digit_token_ids,
        data_collator=data_collator,
        callbacks=callbacks,
        compute_metrics=compute_metrics,
        **dataset_module,
        **tokenizer_module,
    )

    # Training
    if training_args.do_train:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
        if training_args.should_save and use_value_head:
            fix_valuehead_checkpoint(model, training_args.output_dir, getattr(training_args, "save_safetensors", True))

        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        if trainer.is_world_process_zero() and finetuning_args.plot_loss:
            keys = ["loss"]
            if isinstance(dataset_module.get("eval_dataset"), dict):
                keys += sum(
                    [[f"eval_{key}_loss", f"eval_{key}_accuracy"] for key in dataset_module["eval_dataset"].keys()], []
                )
            else:
                keys += ["eval_loss", "eval_accuracy"]

            plot_loss(training_args.output_dir, keys=keys)

    # Evaluation
    if training_args.do_eval:
        metrics = trainer.evaluate(metric_key_prefix="eval")
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Predict
    if training_args.do_predict:
        predict_results = trainer.predict(dataset_module["eval_dataset"], metric_key_prefix="predict")
        trainer.log_metrics("predict", predict_results.metrics)
        trainer.save_metrics("predict", predict_results.metrics)
        trainer.save_predictions(predict_results)

    # Create model card
    create_modelcard_and_push(trainer, model_args, data_args, training_args, finetuning_args)
