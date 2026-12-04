# datasets/multitask_sampler.py

import math
from typing import List, Iterator, Optional
import torch
from torch.utils.data import Sampler


class EqualTaskBatchSampler(Sampler[List[int]]):
    """
    BatchSampler for multi-task learning across datasets.
    
    Supports:
      - 3 datasets (GLaS, MoNuSeg, MoNuSAC):
        Defaults to strict 1:2:2 task sampling per batch (configurable via `task_ratio`):
          - 1/5 (2 at batch_size=10) samples from Dataset 0 (GLaS, 512px)
          - 2/5 (4 at batch_size=10) samples from Dataset 1 (MoNuSeg, 256px)
          - 2/5 (4 at batch_size=10) samples from Dataset 2 (MoNuSAC, 256px)
        Batch size must be a multiple of sum(task_ratio) (e.g. 5, 10, 15, 20 for 1:2:2).

      - 2 datasets (GLaS, MoNuSAC):
        Defaults to strict 1:1 task sampling per batch (configurable via `task_ratio`):
          - Exactly half (batch_size // 2) samples from Dataset 0 (GLaS)
          - Exactly half (batch_size // 2) samples from Dataset 1 (MoNuSAC)
        Batch size must be a multiple of sum(task_ratio) (e.g. 4, 8, 12 for 1:1).
    
    Handles dataset size disparities via cyclic independent shuffling:
    When a smaller dataset exhausts its patches, its index pool is reshuffled
    with a new random permutation and wrapped around, preventing starvation of
    larger datasets without repetitive correlation patterns.
    """
    def __init__(
        self,
        dataset_lengths: List[int],
        batch_size: int = 10,
        shuffle: bool = True,
        drop_last: bool = False,
        steps_per_epoch: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        shuffle_within_batch: Optional[bool] = None,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        task_ratio: Optional[List[int]] = None,
    ):
        num_datasets = len(dataset_lengths)
        if num_datasets not in (2, 3):
            raise ValueError(f"EqualTaskBatchSampler requires 2 or 3 dataset lengths, got {num_datasets}")
        for i, l in enumerate(dataset_lengths):
            if l <= 0:
                raise ValueError(f"Dataset length for dataset {i} must be > 0, got {l}")

        if task_ratio is None:
            task_ratio = [1, 2, 2] if num_datasets == 3 else [1, 1]
        else:
            task_ratio = [int(r) for r in task_ratio]
            if len(task_ratio) != num_datasets or any(r <= 0 for r in task_ratio):
                raise ValueError(f"task_ratio ({task_ratio}) must have {num_datasets} positive integers.")

        ratio_sum = sum(task_ratio)
        if batch_size % ratio_sum != 0:
            ratio_str = ":".join(str(r) for r in task_ratio)
            raise ValueError(
                f"batch_size ({batch_size}) must be a multiple of {ratio_sum} "
                f"(e.g. {ratio_sum}, {ratio_sum * 2}, {ratio_sum * 3}) to ensure {ratio_str} task sampling."
            )

        scale = batch_size // ratio_sum
        self.task_ratio = list(task_ratio)
        self.task_k = [r * scale for r in task_ratio]
        if num_datasets == 3:
            self.k_glas, self.k_monuseg, self.k_monusac = self.task_k
        else:  # num_datasets == 2 (GLaS and MoNuSAC)
            self.k_glas = self.task_k[0]
            self.k_monuseg = 0
            self.k_monusac = self.task_k[1]

        self.num_datasets = num_datasets
        self.dataset_lengths = dataset_lengths
        self.batch_size = batch_size
        self.k = self.k_glas
        self.shuffle = shuffle
        self.shuffle_within_batch = shuffle if shuffle_within_batch is None else shuffle_within_batch
        self.drop_last = drop_last
        self.generator = generator
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.seed = int(seed)
        self.epoch = 0

        # Cumulative offsets to map local dataset index to global concatenated index
        self.offsets = [0]
        for l in dataset_lengths[:-1]:
            self.offsets.append(self.offsets[-1] + l)
        self.total_size = sum(dataset_lengths)

        # Global epoch length: enough batches so every dataset is covered at least once
        if steps_per_epoch is not None:
            global_batches = steps_per_epoch
        else:
            if drop_last:
                global_batches = max(l // k for l, k in zip(dataset_lengths, self.task_k))
            else:
                global_batches = max(math.ceil(l / k) for l, k in zip(dataset_lengths, self.task_k))

        if self.world_size > 1:
            self.num_batches = global_batches // self.world_size
            self.global_num_batches = self.num_batches * self.world_size
        else:
            self.num_batches = global_batches
            self.global_num_batches = global_batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _get_permutation(self, length: int, gen: Optional[torch.Generator] = None) -> torch.Tensor:
        if self.shuffle:
            return torch.randperm(length, generator=gen if gen is not None else self.generator)
        return torch.arange(length)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        # Use a deterministic epoch generator when DDP is active so all ranks shard disjoint slices cleanly
        epoch_gen = self.generator
        if self.world_size > 1 and epoch_gen is None:
            epoch_gen = torch.Generator()
            epoch_gen.manual_seed(self.seed + self.epoch)

        pools = [self._get_permutation(l, gen=epoch_gen).tolist() for l in self.dataset_lengths]
        ptrs = [0] * self.num_datasets

        for b_idx in range(self.global_num_batches):
            batch = []
            for d_idx in range(self.num_datasets):
                d_len = self.dataset_lengths[d_idx]
                offset = self.offsets[d_idx]
                k_task = self.task_k[d_idx]
                d_samples = []

                while len(d_samples) < k_task:
                    remaining_needed = k_task - len(d_samples)
                    available = d_len - ptrs[d_idx]

                    if available >= remaining_needed:
                        slice_end = ptrs[d_idx] + remaining_needed
                        d_samples.extend(pools[d_idx][ptrs[d_idx]:slice_end])
                        ptrs[d_idx] = slice_end
                        if ptrs[d_idx] == d_len:
                            pools[d_idx] = self._get_permutation(d_len, gen=epoch_gen).tolist()
                            ptrs[d_idx] = 0
                    else:
                        d_samples.extend(pools[d_idx][ptrs[d_idx]:])
                        pools[d_idx] = self._get_permutation(d_len, gen=epoch_gen).tolist()
                        ptrs[d_idx] = 0

                batch.extend([idx + offset for idx in d_samples])

            if self.shuffle_within_batch:
                perm = torch.randperm(len(batch), generator=epoch_gen).tolist()
                batch = [batch[p] for p in perm]

            if (b_idx % self.world_size) == self.rank:
                yield batch

