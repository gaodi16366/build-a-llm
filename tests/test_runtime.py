import random

import pytest
import torch

from build_llm.runtime import runtime_report, seed_everything, select_device


def test_explicit_cpu_policy_returns_cpu() -> None:
    assert select_device("cpu") == torch.device("cpu")


def test_unknown_device_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="device policy"):
        select_device("tpu")  # type: ignore[arg-type]


def test_unavailable_explicit_backend_is_rejected() -> None:
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            select_device("cuda")


def test_seed_everything_repeats_python_and_torch_values() -> None:
    seed_everything(123)
    first = (random.random(), torch.rand(3))
    seed_everything(123)
    second = (random.random(), torch.rand(3))
    assert first[0] == second[0]
    torch.testing.assert_close(first[1], second[1])


def test_runtime_report_contains_reproducibility_fields() -> None:
    report = runtime_report(torch.device("cpu"))
    assert report["device"] == "cpu"
    assert report["python"]
    assert report["pytorch"] == torch.__version__
    assert set(report) == {"python", "pytorch", "device", "cuda", "mps"}
