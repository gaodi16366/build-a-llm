from __future__ import annotations

import platform
import random
from typing import Literal

import torch

DevicePolicy = Literal["auto", "cpu", "cuda", "mps"]


def select_device(policy: DevicePolicy = "auto") -> torch.device:
    if policy not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError(
            f"Unknown device policy {policy!r}; expected auto, cpu, cuda, or mps"
        )
    if policy == "cpu":
        return torch.device("cpu")
    if policy == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if policy == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int, deterministic: bool = False) -> None:
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)


def runtime_report(device: torch.device) -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "device": str(device),
        "cuda": torch.version.cuda or "unavailable",
        "mps": str(torch.backends.mps.is_available()).lower(),
    }
