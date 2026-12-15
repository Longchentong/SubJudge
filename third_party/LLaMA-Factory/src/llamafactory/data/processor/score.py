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

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Optional

from ...extras import logging
from ..data_utils import Role
from .processor_utils import DatasetProcessor, infer_seqlen


if TYPE_CHECKING:
    from ..mm_plugin import AudioInput, ImageInput, VideoInput


logger = logging.get_logger(__name__)


class ScoreDatasetProcessor(DatasetProcessor):
    r"""Processor for the matrix Bradley-Terry reward stage.

    The model scores the prompt itself (e.g. an instruction together with an image), so no response is
    concatenated. Each example only carries the prompt (with optional media) and a scalar ground-truth
    score; the score is read from the last prompt token by the value head. The preference signal is built
    from the batch-wise score matrix inside the trainer.
    """

    def _encode_data_example(
        self,
        prompt: list[dict[str, str]],
        system: Optional[str],
        tools: Optional[str],
        images: list["ImageInput"],
        videos: list["VideoInput"],
        audios: list["AudioInput"],
    ) -> list[int]:
        # only the prompt (instruction + media) is encoded; the score is read at the last token
        messages = prompt + [{"role": Role.ASSISTANT.value, "content": ""}]
        messages = self.template.mm_plugin.process_messages(messages, images, videos, audios, self.processor)
        input_ids, _ = self.template.encode_oneturn(self.tokenizer, messages, system, tools)
        input_ids, _ = self.template.mm_plugin.process_token_ids(
            input_ids, None, images, videos, audios, self.tokenizer, self.processor
        )
        if len(input_ids) > self.data_args.cutoff_len:
            raise ValueError(f"Score input exceeds cutoff_len (refusing to truncate): {len(input_ids)} > {self.data_args.cutoff_len}")
        source_len, _ = infer_seqlen(len(input_ids), 0, self.data_args.cutoff_len)
        input_ids = input_ids[:source_len]
        return input_ids

    def preprocess_dataset(self, examples: dict[str, list[Any]]) -> dict[str, list[Any]]:
        # build inputs with format `<bos> X` (prompt only) and attach a scalar score per example
        model_inputs = defaultdict(list)
        for i in range(len(examples["_prompt"])):
            if len(examples["_prompt"][i]) % 2 != 1:
                logger.warning_rank0("Dropped invalid example: {}".format(examples["_prompt"][i]))
                continue

            score = examples["_score"][i]
            if score is None:
                logger.warning_rank0("Dropped example without a score.")
                continue

            input_ids = self._encode_data_example(
                prompt=examples["_prompt"][i],
                system=examples["_system"][i],
                tools=examples["_tools"][i],
                images=examples["_images"][i] or [],
                videos=examples["_videos"][i] or [],
                audios=examples["_audios"][i] or [],
            )
            model_inputs["input_ids"].append(input_ids)
            model_inputs["attention_mask"].append([1] * len(input_ids))
            model_inputs["scores"].append(float(score))
            policy_id = examples.get("_policy_id", [None] * len(examples["_prompt"]))[i]
            if policy_id is not None:
                if isinstance(policy_id, bool) or not isinstance(policy_id, int) or policy_id < 1:
                    raise ValueError(f"policy_id must be a positive integer, got {policy_id!r}")
                model_inputs["policy_ids"].append(policy_id)
            model_inputs["images"].append(examples["_images"][i])
            model_inputs["videos"].append(examples["_videos"][i])
            model_inputs["audios"].append(examples["_audios"][i])

        return model_inputs

    def print_data_example(self, example: dict[str, list[int]]) -> None:
        print("input_ids:\n{}".format(example["input_ids"]))
        print("inputs:\n{}".format(self.tokenizer.decode(example["input_ids"], skip_special_tokens=False)))
        print("score:\n{}".format(example["scores"]))
