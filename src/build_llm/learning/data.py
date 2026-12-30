from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset


def make_regression_data(
    n_samples: int = 64, seed: int = 123
) -> tuple[Tensor, Tensor]:
    if n_samples < 1:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    generator = torch.Generator().manual_seed(seed)
    features = torch.rand((n_samples, 1), generator=generator)
    targets = features * 2 + 0.5
    return features, targets


def make_regression_loader(
    features: Tensor,
    targets: Tensor,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    if features.shape != targets.shape:
        raise ValueError(
            f"features and targets must share a shape, got "
            f"{tuple(features.shape)} and {tuple(targets.shape)}"
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(features, targets),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )
