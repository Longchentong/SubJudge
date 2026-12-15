# Added by the SubJudge authors in 2026 for the score stage. Distributed under the Apache License,
# Version 2.0, with the rest of this directory (see LICENSE).

"""Policy-homogeneous batches with exact sample coverage under Accelerate sharding."""

import math
import random
from collections import defaultdict

from torch.utils.data import Sampler


class PolicyBatchSampler(Sampler[list[int]]):
    """Emit groups of rank-local batches, with one Policy per distributed step.

    Each Policy's rows are divided across as many steps as needed to respect the
    local batch limit. Remainders are distributed across those steps, rather
    than discarded or filled with repeated examples. Counts must be divisible
    by world size; the frozen four-Policy splits satisfy that constraint.

    Accelerate must use split_batches=False and even_batches=False. Setting
    batch_size=None tells BatchSamplerShard that the balanced batch sizes vary.
    """

    batch_size = None
    drop_last = False

    def __init__(self, policy_ids: list[int], local_batch_size: int, world_size: int, seed: int, shuffle: bool):
        if local_batch_size < 2 or world_size < 1:
            raise ValueError("Policy batches require local_batch_size >= 2 and world_size >= 1.")
        self.members = defaultdict(list)
        for index, policy in enumerate(policy_ids):
            if isinstance(policy, bool) or not isinstance(policy, int) or policy < 1:
                raise ValueError(f"Invalid policy_id: {policy!r}")
            self.members[policy].append(index)
        if not self.members:
            raise ValueError("Cannot form Policy batches from an empty dataset.")
        self.local_batch_size = local_batch_size
        self.world_size = world_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0
        self.step_counts = {}
        for policy, members in self.members.items():
            if len(members) % world_size:
                raise ValueError(f"Policy {policy} count {len(members)} must be divisible by world_size={world_size}.")
            rank_count = len(members) // world_size
            steps = math.ceil(rank_count / local_batch_size)
            if rank_count // steps < 2:
                raise ValueError(f"Policy {policy} has too few rows for two examples per rank and step.")
            self.step_counts[policy] = steps

    def __len__(self) -> int:
        return sum(self.step_counts.values()) * self.world_size

    @property
    def sampler(self):
        # DataLoaderShard reaches the epoch owner through
        # BatchSamplerShard.batch_sampler.sampler after distributed wrapping.
        return self

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        groups = []
        for policy in sorted(self.members):
            members = self.members[policy].copy()
            if self.shuffle:
                rng.shuffle(members)
            small, extra = divmod(len(members) // self.world_size, self.step_counts[policy])
            start = 0
            for step in range(self.step_counts[policy]):
                local_size = small + (step < extra)
                block = members[start : start + local_size * self.world_size]
                start += len(block)
                groups.append([block[rank * local_size : (rank + 1) * local_size] for rank in range(self.world_size)])
            assert start == len(members)
        if self.shuffle:
            rng.shuffle(groups)
        return iter(batch for group in groups for batch in group)
