# -*- coding: utf-8 -*-
"""Stage-2 actor sampling with fresh reliable negatives every training epoch.

This module leaves the existing stage2_data.py and its collation/label logic
unchanged. Every valid positive appears once per epoch. Negative samples are
selected without replacement anew at each epoch; status=-1 is never sampled.
"""
from pathlib import Path
import hashlib

import numpy as np
import torch
from hydra.utils import get_original_cwd
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from simlingo_training.dataloader.datamodule import DataModule
from simlingo_training.dataloader.stage2_data import (
    DataModuleStage2,
    Data_LG_Stage2,
    _cached_actor_statuses,
    _negative_quotas,
    _target_negative_count,
)


class EpochActorDistributedSampler(DistributedSampler):
    """Full positive coverage plus reproducible epoch-wise negative sampling.

    ``set_epoch`` is provided by DistributedSampler and is called by Lightning
    before each epoch. The seed does not depend on rank, ensuring all ranks
    select the same global pool before taking non-overlapping rank slices.
    """

    def __init__(self, dataset, source_pools, negative_quotas, seed,
                 num_replicas, rank):
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=True,
            seed=int(seed),
            drop_last=False,
        )
        if len(source_pools) != len(negative_quotas):
            raise ValueError("Actor source pools and negative quotas differ")
        self.source_pools = source_pools
        self.negative_quotas = [int(n) for n in negative_quotas]
        self.positive_count = sum(len(pool["positive"]) for pool in source_pools)
        self.negative_count = sum(self.negative_quotas)
        selected_total = self.positive_count + self.negative_count
        if selected_total <= 0 or selected_total % self.num_replicas:
            raise ValueError("Actor selection must split equally across ranks")
        for pool, count in zip(source_pools, self.negative_quotas):
            if count < 0 or count > len(pool["negative"]):
                raise ValueError("Invalid reliable negative quota")

        # The underlying datasets contain the entire 'all' bucket, but only
        # the selected indices count toward the epoch and LR scheduler length.
        self.total_size = selected_total
        self.num_samples = selected_total // self.num_replicas

    def __iter__(self):
        # A different but reproducible negative subset for every epoch.
        # In DDP the seed is deliberately identical on every rank.
        rng = np.random.default_rng(
            np.random.SeedSequence([int(self.seed), int(self.epoch)])
        )
        chosen = []
        negative_fingerprint = hashlib.sha256()
        offset = 0
        for pool, quota in zip(self.source_pools, self.negative_quotas):
            positive = np.asarray(pool["positive"], dtype=np.int64)
            negative = rng.choice(pool["negative"], size=quota, replace=False)
            negative = np.asarray(negative, dtype=np.int64)
            chosen.extend((positive + offset, negative + offset))
            negative_fingerprint.update(negative.tobytes())
            offset += len(pool["dataset"])

        if offset != len(self.dataset):
            raise RuntimeError("Actor pool offsets disagree with training dataset")
        indices = np.concatenate(chosen)
        if len(indices) != self.total_size:
            raise RuntimeError("Actor sampler selected an incorrect epoch size")
        # Shuffle all selected examples, then shard without padding or repeats.
        indices = rng.permutation(indices)
        rank_indices = indices[self.rank:self.total_size:self.num_replicas]
        if len(rank_indices) != self.num_samples:
            raise RuntimeError("Actor sampler produced an uneven DDP shard")

        if self.rank == 0:
            print(
                f"[Stage2 Actor sampling] epoch={self.epoch} "
                f"positive={self.positive_count} "
                f"negative={self.negative_count} "
                f"negative_subset_id={negative_fingerprint.hexdigest()[:12]} "
                f"samples_per_rank={self.num_samples}",
                flush=True,
            )
        return iter(rank_indices.tolist())


class DataModuleStage2Epoch(DataModuleStage2):
    """Reuse Stage-2 labels/collation with per-epoch actor sampling and fixed validation."""

    # 全局验证帧数（不是每张 GPU 的帧数）。固定 seed 与 epoch/rank 无关。
    VALIDATION_MAX_FRAMES = 10000
    VALIDATION_SUBSET_SEED = 9876

    def _limit_validation_dataset(self):
        # 不改变原始验证集划分；仅在已有 val 数据集内按来源比例无放回抽样。
        # ConcatDataset 的每个子集对应一个验证数据源的 all bucket。
        full_dataset = self.val_dataset
        if not isinstance(full_dataset, torch.utils.data.ConcatDataset):
            raise TypeError("Expected original ConcatDataset for validation")
        total = len(full_dataset)
        trainer = getattr(self, "trainer", None)
        world_size = int(getattr(trainer, "world_size", 1))
        rank = int(getattr(trainer, "global_rank", 0))
        if world_size < 1:
            raise ValueError("Validation world_size must be positive")
        # DDP 各 rank 等长，不允许 DistributedSampler 为补齐而重复验证样本。
        # 当前 2 GPU 时 10000 恰好整除；其他卡数时至多减少 world_size-1 帧。
        target = min(self.VALIDATION_MAX_FRAMES, total)
        target -= target % world_size
        if target <= 0:
            raise ValueError("Validation dataset has fewer frames than distributed ranks")

        lengths = np.asarray([len(ds) for ds in full_dataset.datasets], dtype=np.int64)
        # Largest remainder：各来源的配额之和严格等于 target，且尽量保持原比例。
        products = lengths * target
        quotas = products // total
        remainder = target - int(quotas.sum())
        order = np.argsort(-(products % total), kind="stable")
        quotas[order[:remainder]] += 1
        rng = np.random.default_rng(self.VALIDATION_SUBSET_SEED)
        selected = []
        source_summary = []
        offset = 0
        for dataset, length, quota in zip(full_dataset.datasets, lengths, quotas):
            count = int(quota)
            local_indices = rng.choice(int(length), size=count, replace=False)
            selected.extend((local_indices + offset).tolist())
            source_summary.append({
                "source": type(dataset).__name__,
                "original": int(length),
                "selected": count,
            })
            offset += int(length)
        # 固定打乱，避免各 rank/batch 按数据源聚集；后续 epoch 不再重抽。
        indices = rng.permutation(np.asarray(selected, dtype=np.int64))
        if len(indices) != target or len(np.unique(indices)) != target:
            raise RuntimeError("Validation subset contains incorrect or repeated indices")
        self.val_dataset = torch.utils.data.Subset(full_dataset, indices.tolist())
        if rank == 0:
            fingerprint = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()[:12]
            print(
                f"[Stage2 Validation] original={total}, selected={target}, "
                f"seed={self.VALIDATION_SUBSET_SEED}, subset_id={fingerprint}, "
                f"samples_per_rank={target // world_size}, sources={source_summary}",
                flush=True,
            )

    def val_dataloader(self):
        # 只修改验证 DataLoader；train/predict DataLoader 仍使用原实现。
        trainer = getattr(self, "trainer", None)
        world_size = int(getattr(trainer, "world_size", 1))
        rank = int(getattr(trainer, "global_rank", 0))
        if len(self.val_dataset) % world_size:
            raise RuntimeError("Validation subset must divide evenly across ranks")
        sampler = None
        if world_size > 1:
            # Lightning 识别 DistributedSampler，不会再替换此固定顺序的 sampler。
            sampler = DistributedSampler(
                self.val_dataset, num_replicas=world_size, rank=rank,
                shuffle=False, drop_last=False,
            )
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
            collate_fn=self.dl_collate_fn,
            sampler=sampler,
            pin_memory=True,
        )

    def setup(self, stage=None):
        if self.predict or not bool(getattr(self, "stage2_actor_balanced_sampling", False)):
            result = super().setup(stage)
            if not self.predict:
                self._limit_validation_dataset()
            return result

        # Invoke the original base setup without the one-time negative subset
        # created by DataModuleStage2.setup. Then cap the existing validation set.
        DataModule.setup(self, stage)
        self._limit_validation_dataset()
        if self.train_dataset is None:
            raise ValueError("Actor-focused training needs a nonempty training dataset")
        if not isinstance(self.train_dataset, torch.utils.data.ConcatDataset):
            raise TypeError("Expected original ConcatDataset from DataModule.setup")

        positive_ratio = float(getattr(self, "stage2_actor_positive_ratio", 1.0 / 3.0))
        cache_setting = str(getattr(
            self, "stage2_actor_sampling_cache_dir", "outputs/stage2_actor_sampling_cache"
        ))
        cache_directory = Path(cache_setting)
        if not cache_directory.is_absolute():
            cache_directory = Path(get_original_cwd()) / cache_directory

        # Only one complete 'all' bucket per source, as in the existing Stage-2
        # sampler. This avoids counting overlapping bucket frames repeatedly.
        source_datasets = {}
        for source_dataset in self.train_dataset.datasets:
            if str(getattr(source_dataset, "bucket_name", "")) != "all":
                continue
            source = "lg" if isinstance(source_dataset, Data_LG_Stage2) else "driving"
            if source in source_datasets:
                raise ValueError(f"Duplicate all-bucket training dataset for {source}")
            source_datasets[source] = source_dataset
        if not source_datasets:
            raise ValueError("Cannot find full bucket_name='all' training datasets")
        if self.driving_dataset is not None and "driving" not in source_datasets:
            raise ValueError("The full Driving 'all' bucket is missing")
        if self.dreamer_dataset is not None and "lg" not in source_datasets:
            raise ValueError("The full LG 'all' bucket is missing")

        source_pools = []
        for source in ("driving", "lg"):
            if source not in source_datasets:
                continue
            source_dataset = source_datasets[source]
            statuses = _cached_actor_statuses(source_dataset, cache_directory, source)
            positive = np.flatnonzero(statuses == 1)
            negative = np.flatnonzero(statuses == 0)
            if len(positive) == 0 or len(negative) == 0:
                raise ValueError(
                    f"{source} full training bucket requires both positive and "
                    f"reliable negative Actor labels (found {len(positive)}/{len(negative)})"
                )
            source_pools.append({
                "source": source,
                "dataset": source_dataset,
                "positive": positive,
                "negative": negative,
                "unknown": int(np.count_nonzero(statuses == -1)),
            })

        total_positive = sum(len(pool["positive"]) for pool in source_pools)
        negative_capacity = sum(len(pool["negative"]) for pool in source_pools)
        trainer = getattr(self, "trainer", None)
        world_size = int(getattr(trainer, "world_size", 1))
        rank = int(getattr(trainer, "global_rank", 0))
        training_block = world_size * int(self.batch_size)
        selected_negative = _target_negative_count(
            total_positive, positive_ratio, training_block, negative_capacity
        )
        quotas = _negative_quotas(source_pools, selected_negative)

        # Preserve all eligible source frames in the backing datasets. The
        # sampler—not a fixed Subset—chooses the negatives on each __iter__.
        self.train_dataset = torch.utils.data.ConcatDataset(
            [pool["dataset"] for pool in source_pools]
        )
        self.sampler_train = EpochActorDistributedSampler(
            dataset=self.train_dataset,
            source_pools=source_pools,
            negative_quotas=quotas,
            seed=int(getattr(self, "stage2_actor_negative_seed", 9876)),
            num_replicas=world_size,
            rank=rank,
        )
        actual_positive_ratio = total_positive / (total_positive + selected_negative)
        source_summary = {
            pool["source"]: {
                "positive_all": len(pool["positive"]),
                "reliable_negative_per_epoch": quota,
                "reliable_negative_available": len(pool["negative"]),
                "unknown_excluded": pool["unknown"],
            }
            for pool, quota in zip(source_pools, quotas)
        }
        print(
            "[Stage2 Actor sampling] all positives once per epoch; "
            "reliable negatives reselected every epoch without replacement; "
            f"positive={total_positive}, reliable_negative={selected_negative}, "
            f"actual_ratio={actual_positive_ratio:.4%}/"
            f"{1.0 - actual_positive_ratio:.4%}; "
            f"sources={source_summary}; training_block={training_block}; "
            "validation=fixed proportional subset",
            flush=True,
        )
