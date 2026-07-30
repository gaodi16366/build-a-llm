# Phase 1: PyTorch Foundations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create a reproducible Python project and complete an executable PyTorch foundation that trains, checkpoints, resumes, and verifies a small neural network on every supported device.

**Architecture:** Use a `src`-layout Python package with a small `runtime` boundary for device selection and reproducibility, and a `learning` boundary for Appendix A examples. Guided notebooks consume these tested interfaces; they do not contain unique training logic.

**Tech Stack:** Python 3.11+, uv, PyTorch 2.4+, JupyterLab, nbconvert, pytest, Ruff

## Global Constraints

- Use a concept-first learning cycle: explain, experiment, implement, inspect,
  then add automated verification. Do not run deliberately failing tests before
  implementation.
- Use Python `>=3.11,<3.14`.
- Use PyTorch `>=2.4`; do not depend on external LLM libraries.
- Core correctness tests must pass on CPU.
- Device policy must support CUDA, Apple MPS, and CPU.
- Prefer CUDA for full training, MPS for compatible local experiments, and CPU as the universal fallback.
- Apply random seeds to Python and PyTorch.
- Keep datasets, downloaded weights, generated notebooks, and checkpoints out of Git unless they are explicit small test fixtures.
- Put reusable logic in `src/build_llm/`; notebooks are the teaching surface.
- Do not add Kaggle or Colab launchers in this phase. They first become useful with the pretraining runner; phase 1 only establishes the portable runtime contract they will consume.

## Planned File Map

```text
.
├── .gitignore
├── README.md
├── pyproject.toml
├── notebooks/
│   └── appendix_a/
│       ├── 01_tensor_fundamentals.ipynb
│       └── 02_training_workflow.ipynb
├── reference/
│   └── appendix_a.md
├── src/
│   └── build_llm/
│       ├── __init__.py
│       ├── runtime.py
│       └── learning/
│           ├── __init__.py
│           ├── data.py
│           └── linear_regression.py
└── tests/
    ├── test_notebooks.py
    ├── test_runtime.py
    └── learning/
        ├── test_data.py
        └── test_linear_regression.py
```

Responsibilities:

- `runtime.py`: device resolution, seeding, and environment reporting.
- `learning/data.py`: a deterministic toy regression dataset and data loader.
- `learning/linear_regression.py`: the first `nn.Module`, optimization loop, and resumable checkpoint.
- `01_tensor_fundamentals.ipynb`: tensor creation, shape, dtype, indexing, broadcasting, matrix multiplication, and autograd.
- `02_training_workflow.ipynb`: datasets, data loaders, modules, optimization, evaluation, save, and resume.
- `test_notebooks.py`: execute committed notebooks from a clean kernel.
- `reference/appendix_a.md`: reading map, exercises, commands, and phase recap.

---

### Task 1: Establish the project and portable runtime

**Files:**

- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `README.md`
- Create: `src/build_llm/__init__.py`
- Create: `src/build_llm/runtime.py`
- Create: `tests/test_runtime.py`

**Interfaces:**

- Consumes: Python, PyTorch device backends.
- Produces: `DevicePolicy = Literal["auto", "cpu", "cuda", "mps"]`,
  `select_device(policy: DevicePolicy = "auto") -> torch.device`,
  `seed_everything(seed: int, deterministic: bool = False) -> None`, and
  `runtime_report(device: torch.device) -> dict[str, str]`.

- [ ] **Step 1: Write the package metadata**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "build-llm"
version = "0.1.0"
description = "A tested, from-scratch GPT learning project"
readme = "README.md"
requires-python = ">=3.11,<3.14"
dependencies = [
  "torch>=2.4",
]

[dependency-groups]
dev = [
  "ipykernel>=6.29",
  "jupyterlab>=4.2",
  "nbconvert>=7.16",
  "pytest>=8.3",
  "ruff>=0.8",
]

[tool.hatch.build.targets.wheel]
packages = ["src/build_llm"]

[tool.pytest.ini_options]
addopts = "-ra"
testpaths = ["tests"]

[tool.ruff]
line-length = 88
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM"]
```

Create `.gitignore`:

```gitignore
.venv/
.pytest_cache/
.ruff_cache/
__pycache__/
*.py[cod]
.ipynb_checkpoints/
data/
checkpoints/
artifacts/
*.pt
*.pth
```

Create `README.md`:

```markdown
# Build an LLM From Scratch

A notebook-led, test-backed implementation following Sebastian Raschka's
*Build a Large Language Model (From Scratch)*.

## Setup

```bash
uv sync
uv run pytest
uv run jupyter lab
```

Implementation code lives in `src/build_llm`, guided work in `notebooks`, and
independent attempts in `exercises`.
```

- [ ] **Step 2: Record the post-implementation runtime checks**

Read these checks as the observable behaviors the lesson must demonstrate. Do
not create `tests/test_runtime.py` yet.

The eventual `tests/test_runtime.py` will contain:

```python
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
```

- [ ] **Step 3: Explore device availability and reproducibility**

Run:

```bash
uv sync
uv run python -c "import torch; print('cuda', torch.cuda.is_available()); print('mps', torch.backends.mps.is_available()); torch.manual_seed(123); print(torch.rand(3))"
```

Expected: the command reports available accelerators and prints three
seed-controlled values. Discuss why an automatic policy still needs explicit
failure for a requested-but-unavailable backend.

- [ ] **Step 4: Implement the runtime boundary**

Create `src/build_llm/__init__.py`:

```python
"""From-scratch GPT learning package."""
```

Create `src/build_llm/runtime.py`:

```python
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
```

- [ ] **Step 5: Add regression tests and run static checks**

Create `tests/test_runtime.py` from the checks recorded in Step 2, then run:

Run:

```bash
uv run pytest tests/test_runtime.py -v
uv run ruff check .
uv run ruff format --check .
```

Expected: all runtime tests pass and both Ruff commands exit successfully.

- [ ] **Step 6: Commit the project foundation**

```bash
git add .gitignore README.md pyproject.toml src/build_llm/__init__.py src/build_llm/runtime.py tests/test_runtime.py uv.lock
git commit -m "build: establish PyTorch learning project"
```

---

### Task 2: Create the tensor and autograd deep-dive

**Files:**

- Create: `notebooks/appendix_a/01_tensor_fundamentals.ipynb`
- Create: `tests/test_notebooks.py`

**Interfaces:**

- Consumes: installed `build_llm` package and PyTorch.
- Produces: an executable notebook and `NOTEBOOKS` manifest used by later notebook tasks.

- [ ] **Step 1: Record the clean-kernel verification harness**

Keep this harness as the post-lesson verification. Do not create
`tests/test_notebooks.py` until after the notebook is complete.

The eventual `tests/test_notebooks.py` will contain:

```python
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    ROOT / "notebooks" / "appendix_a" / "01_tensor_fundamentals.ipynb",
]


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_executes(notebook: Path, tmp_path: Path) -> None:
    result = subprocess.run(
        [
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--ExecutePreprocessor.timeout=120",
            "--output-dir",
            str(tmp_path),
            str(notebook),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
```

- [ ] **Step 2: Explore tensor rank and broadcasting interactively**

Run:

```bash
uv run python -c "import torch; x=torch.arange(6).reshape(2,3); b=torch.tensor([10,20,30]); print(x); print(x+b); print((x+b).shape)"
```

Expected: a `(3,)` vector broadcasts across both rows of a `(2, 3)` matrix.
Explain the result before creating the guided notebook.

- [ ] **Step 3: Create the guided notebook**

Create `notebooks/appendix_a/01_tensor_fundamentals.ipynb` with these cells in
order:

1. Markdown: session goals and the rule that dimensions describe meaning.
2. Code: import `torch`, print its version, call `seed_everything(123)`, and
   select the automatic device.
3. Code: construct scalar, vector, matrix, and rank-3 tensors; assert shapes
   `()`, `(3,)`, `(2, 3)`, and `(2, 2, 3)`.
4. Markdown: predict the output shape of broadcasting `(2, 3) + (3,)`.
5. Code: perform the broadcast, assert `(2, 3)`, and verify the first row.
6. Markdown: derive matrix multiplication dimensions `(2, 3) @ (3, 4)`.
7. Code: perform the multiplication and assert output shape `(2, 4)`.
8. Code: demonstrate indexing, slicing, reshape, transpose, dtype conversion,
   and moving a tensor to the selected device.
9. Markdown: derive the gradient of `y = mean((wx - target)^2)` with respect to
   scalar `w`.
10. Code: compute the loss, call `backward()`, compare `w.grad` with the
    hand-derived gradient using `torch.testing.assert_close`, then clear the
    gradient.
11. Markdown: exercises asking the learner to predict a batched matrix
    multiplication shape, repair a dtype mismatch, and explain why gradients
    accumulate.
12. Code: executable exercise checks with assertions.
13. Markdown: recap covering shape, dtype, device, and gradient.

The notebook must use only small literal tensors, finish in under 30 seconds on
CPU, contain no network access, and leave every assertion enabled.

- [ ] **Step 4: Add clean-kernel verification, execute, and inspect**

Create `tests/test_notebooks.py` from the harness recorded in Step 1, then run:

Run:

```bash
uv run pytest tests/test_notebooks.py -v
```

Expected: PASS for `01_tensor_fundamentals`.

Open the executed copy created by `nbconvert` and confirm that every expected
shape and gradient is displayed and no cell contains a traceback.

- [ ] **Step 5: Commit the tensor lesson**

```bash
git add notebooks/appendix_a/01_tensor_fundamentals.ipynb tests/test_notebooks.py
git commit -m "learn: add tensor and autograd foundations"
```

---

### Task 3: Build deterministic mini-batch data

**Files:**

- Create: `src/build_llm/learning/__init__.py`
- Create: `src/build_llm/learning/data.py`
- Create: `tests/learning/test_data.py`

**Interfaces:**

- Consumes: PyTorch `TensorDataset` and `DataLoader`.
- Produces:
  `make_regression_data(n_samples: int = 64, seed: int = 123) -> tuple[Tensor, Tensor]`
  and
  `make_regression_loader(features: Tensor, targets: Tensor, *, batch_size: int, shuffle: bool, seed: int) -> DataLoader`.

- [ ] **Step 1: Record the post-implementation data checks**

Use these examples as the lesson's expected observations. Do not create
`tests/learning/test_data.py` yet.

The eventual `tests/learning/test_data.py` will contain:

```python
import pytest
import torch

from build_llm.learning.data import make_regression_data, make_regression_loader


def test_regression_data_has_expected_shape_and_values() -> None:
    features, targets = make_regression_data(n_samples=8, seed=7)
    assert features.shape == (8, 1)
    assert targets.shape == (8, 1)
    torch.testing.assert_close(targets, 2.0 * features + 0.5)


def test_regression_data_repeats_for_the_same_seed() -> None:
    first = make_regression_data(n_samples=8, seed=7)
    second = make_regression_data(n_samples=8, seed=7)
    torch.testing.assert_close(first[0], second[0])
    torch.testing.assert_close(first[1], second[1])


def test_loader_emits_complete_mini_batches() -> None:
    features, targets = make_regression_data(n_samples=8, seed=7)
    loader = make_regression_loader(
        features, targets, batch_size=4, shuffle=False, seed=7
    )
    batches = list(loader)
    assert len(batches) == 2
    assert batches[0][0].shape == (4, 1)
    assert batches[0][1].shape == (4, 1)


def test_invalid_batch_size_is_rejected() -> None:
    features, targets = make_regression_data(n_samples=8, seed=7)
    with pytest.raises(ValueError, match="batch_size"):
        make_regression_loader(
            features, targets, batch_size=0, shuffle=False, seed=7
        )
```

- [ ] **Step 2: Explore batching directly with PyTorch**

Run:

```bash
uv run python -c "import torch; from torch.utils.data import DataLoader, TensorDataset; x=torch.arange(8, dtype=torch.float32).reshape(-1,1); print([batch[0].shape for batch in DataLoader(TensorDataset(x, 2*x+0.5), batch_size=4)])"
```

Expected: two feature batches, each with shape `(4, 1)`. Explain the
relationship among sample count, batch size, and number of batches.

- [ ] **Step 3: Implement the deterministic data helpers**

Create `src/build_llm/learning/__init__.py`:

```python
"""Small, tested examples used by the PyTorch foundation notebooks."""
```

Create `src/build_llm/learning/data.py`:

```python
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
    targets = 2.0 * features + 0.5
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
```

- [ ] **Step 4: Add data regression tests and verify**

Create `tests/learning/test_data.py` from the checks recorded in Step 1, then
run:

Run:

```bash
uv run pytest tests/learning/test_data.py -v
uv run ruff check src/build_llm/learning tests/learning
```

Expected: all data tests pass and Ruff exits successfully.

- [ ] **Step 5: Commit deterministic mini-batches**

```bash
git add src/build_llm/learning tests/learning/test_data.py
git commit -m "feat: add deterministic learning dataset"
```

---

### Task 4: Train the first neural network

**Files:**

- Create: `src/build_llm/learning/linear_regression.py`
- Create: `tests/learning/test_linear_regression.py`

**Interfaces:**

- Consumes: `make_regression_loader`, `torch.device`.
- Produces: `LinearRegressionModel`,
  `train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float`,
  and
  `evaluate_loss(model: nn.Module, loader: DataLoader, device: torch.device) -> float`.

- [ ] **Step 1: Record the post-implementation model checks**

Treat the following as expected observations for the training lesson. Do not
create `tests/learning/test_linear_regression.py` yet.

The eventual `tests/learning/test_linear_regression.py` will contain:

```python
import torch

from build_llm.learning.data import make_regression_data, make_regression_loader
from build_llm.learning.linear_regression import (
    LinearRegressionModel,
    evaluate_loss,
    train_epoch,
)


def test_model_maps_one_feature_to_one_prediction() -> None:
    model = LinearRegressionModel()
    assert model(torch.ones(4, 1)).shape == (4, 1)


def test_backward_populates_finite_gradients() -> None:
    model = LinearRegressionModel()
    predictions = model(torch.ones(4, 1))
    loss = torch.nn.functional.mse_loss(predictions, torch.zeros(4, 1))
    loss.backward()
    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
    )


def test_training_reduces_loss_and_learns_parameters() -> None:
    torch.manual_seed(123)
    device = torch.device("cpu")
    features, targets = make_regression_data(n_samples=64, seed=123)
    loader = make_regression_loader(
        features, targets, batch_size=8, shuffle=True, seed=123
    )
    model = LinearRegressionModel().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    before = evaluate_loss(model, loader, device)
    for _ in range(20):
        train_epoch(model, loader, optimizer, device)
    after = evaluate_loss(model, loader, device)
    assert after < before * 0.01
    torch.testing.assert_close(
        model.linear.weight.detach().cpu(),
        torch.tensor([[2.0]]),
        atol=0.05,
        rtol=0.0,
    )
    torch.testing.assert_close(
        model.linear.bias.detach().cpu(),
        torch.tensor([0.5]),
        atol=0.05,
        rtol=0.0,
    )
```

- [ ] **Step 2: Inspect a raw linear layer and one gradient update**

Run:

```bash
uv run python -c "import torch; layer=torch.nn.Linear(1,1); x=torch.ones(4,1); loss=layer(x).square().mean(); loss.backward(); print(layer.weight.shape, layer.bias.shape, layer.weight.grad)"
```

Expected: weight shape `(1, 1)`, bias shape `(1,)`, and a populated weight
gradient. Explain which operations created that gradient.

- [ ] **Step 3: Implement the model, training epoch, and evaluation**

Create `src/build_llm/learning/linear_regression.py`:

```python
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader


class LinearRegressionModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[1] != 1:
            raise ValueError(
                f"features must have shape (batch, 1), got {tuple(features.shape)}"
            )
        return self.linear(features)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(features), targets)
        loss.backward()
        optimizer.step()
        batch_size = features.shape[0]
        total_loss += loss.item() * batch_size
        total_examples += batch_size
    return total_loss / total_examples


@torch.no_grad()
def evaluate_loss(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> float:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        loss = nn.functional.mse_loss(model(features), targets)
        batch_size = features.shape[0]
        total_loss += loss.item() * batch_size
        total_examples += batch_size
    return total_loss / total_examples
```

- [ ] **Step 4: Add model regression tests and verify optimization**

Create `tests/learning/test_linear_regression.py` from the checks recorded in
Step 1, then run:

Run:

```bash
uv run pytest tests/learning/test_linear_regression.py -v
uv run pytest tests/learning -v
uv run ruff check src/build_llm/learning tests/learning
```

Expected: all learning tests pass, learned weight is within `0.05` of `2.0`,
learned bias is within `0.05` of `0.5`, and Ruff exits successfully.

- [ ] **Step 5: Commit the first trained module**

```bash
git add src/build_llm/learning/linear_regression.py tests/learning/test_linear_regression.py
git commit -m "feat: train first PyTorch module"
```

---

### Task 5: Add exact checkpoint and resume behavior

**Files:**

- Modify: `src/build_llm/learning/linear_regression.py`
- Modify: `tests/learning/test_linear_regression.py`

**Interfaces:**

- Consumes: `LinearRegressionModel`, optimizer state, epoch number, path.
- Produces:
  `save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, *, epoch: int) -> None`
  and
  `load_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, *, device: torch.device) -> int`.

- [ ] **Step 1: Define the checkpoint state to preserve**

Before implementation, inspect `model.state_dict()` and
`optimizer.state_dict()` in a Python shell. Predict which values are required
to resume training. Record the following as a post-implementation check, but do
not append it to the test file yet:

```python
def test_checkpoint_restores_model_optimizer_and_next_epoch(tmp_path) -> None:
    from build_llm.learning.linear_regression import (
        load_checkpoint,
        save_checkpoint,
    )

    device = torch.device("cpu")
    model = LinearRegressionModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25, momentum=0.9)
    features = torch.ones(2, 1)
    loss = model(features).sum()
    loss.backward()
    optimizer.step()
    expected_parameters = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, optimizer, epoch=3)

    restored_model = LinearRegressionModel()
    restored_optimizer = torch.optim.SGD(
        restored_model.parameters(), lr=0.1, momentum=0.9
    )
    next_epoch = load_checkpoint(
        path, restored_model, restored_optimizer, device=device
    )

    assert next_epoch == 4
    for name, value in restored_model.state_dict().items():
        torch.testing.assert_close(value, expected_parameters[name])
    assert restored_optimizer.param_groups[0]["lr"] == 0.25
    assert restored_optimizer.state_dict()["state"]
```

- [ ] **Step 2: Save and inspect a raw PyTorch payload**

Run:

```bash
uv run python -c "import tempfile, torch; from pathlib import Path; model=torch.nn.Linear(1,1); path=Path(tempfile.gettempdir())/'build-llm-state.pt'; torch.save({'model': model.state_dict(), 'epoch': 0}, path); print(torch.load(path, weights_only=True).keys()); path.unlink()"
```

Expected: the restored payload contains `model` and `epoch`. Explain why that
payload can load weights but cannot yet resume optimizer dynamics.

- [ ] **Step 3: Implement checkpoint save and restore**

Append to `src/build_llm/learning/linear_regression.py`:

```python
from pathlib import Path
from typing import Any


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
) -> None:
    if epoch < 0:
        raise ValueError(f"epoch must be non-negative, got {epoch}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": 1,
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
) -> int:
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError(
            f"Unsupported checkpoint format {payload.get('format_version')!r}"
        )
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng_state"].cpu())
    return int(payload["epoch"]) + 1
```

Move the new `Path` and `Any` imports to the top import block so Ruff's import
sorting passes.

- [ ] **Step 4: Add the checkpoint regression test and verify**

Append the check recorded in Step 1 to
`tests/learning/test_linear_regression.py`, then run:

Run:

```bash
uv run pytest tests/learning/test_linear_regression.py -v
uv run pytest tests/learning -v
uv run ruff check src/build_llm/learning tests/learning
uv run ruff format --check src/build_llm/learning tests/learning
```

Expected: all tests and static checks pass.

- [ ] **Step 5: Commit resumable training state**

```bash
git add src/build_llm/learning/linear_regression.py tests/learning/test_linear_regression.py
git commit -m "feat: add resumable learning checkpoint"
```

---

### Task 6: Complete the training workflow notebook and phase recap

**Files:**

- Create: `notebooks/appendix_a/02_training_workflow.ipynb`
- Modify: `tests/test_notebooks.py`
- Create: `reference/appendix_a.md`

**Interfaces:**

- Consumes: every phase 1 public interface.
- Produces: an end-to-end teaching notebook, verified resume demonstration,
  and a documented readiness gate for chapter 1.

- [ ] **Step 1: Define the notebook's integration outcome**

The notebook must demonstrate the full flow from deterministic samples through
mini-batch training and an exact resume. Record this manifest change for Step
5; do not modify the test yet:

```python
NOTEBOOKS = [
    ROOT / "notebooks" / "appendix_a" / "01_tensor_fundamentals.ipynb",
    ROOT / "notebooks" / "appendix_a" / "02_training_workflow.ipynb",
]
```

- [ ] **Step 2: Run the package examples before composing the lesson**

Run:

```bash
uv run pytest tests/learning -v
```

Expected: all data, training, gradient, and checkpoint checks pass. Use their
observed values when explaining the notebook workflow.

- [ ] **Step 3: Create the end-to-end training notebook**

Create `notebooks/appendix_a/02_training_workflow.ipynb` with these cells in
order:

1. Markdown: session goals and a diagram in text form:
   `Dataset -> DataLoader -> Model -> Loss -> backward -> optimizer`.
2. Code: import phase 1 interfaces, seed with `123`, select the automatic
   device, and display `runtime_report`.
3. Code: build 64 regression examples and display one mini-batch with shapes.
4. Markdown: predict the number and shapes of the linear layer parameters.
5. Code: create `LinearRegressionModel`, print named parameters, and assert
   weight shape `(1, 1)` and bias shape `(1,)`.
6. Markdown: explain `train()`, `eval()`, `zero_grad()`, `backward()`, and
   `step()` in the order used by `train_epoch`.
7. Code: measure initial loss, train for 10 epochs, store epoch losses, and
   assert the final loss is lower.
8. Code: save an epoch-9 checkpoint to a temporary directory, construct a new
   model and optimizer, restore them, and assert the returned epoch is `10`.
9. Code: train the restored objects for 10 more epochs and assert the final
   weight and bias are within `0.05` of `2.0` and `0.5`.
10. Markdown: exercises asking the learner to change batch size, learning rate,
    and shuffle policy, then explain their observed effects.
11. Code: run three small experiment configurations and display their final
    losses without asserting which is best.
12. Markdown: knowledge check covering modules, parameters, gradients,
    mini-batches, device movement, and checkpoint resume.
13. Markdown: phase recap and the explicit readiness criteria for chapter 1.

Use `tempfile.TemporaryDirectory` for checkpoint output so notebook execution
does not dirty the repository. The notebook must finish in under 60 seconds on
CPU and make no network requests.

- [ ] **Step 4: Write the reading map and knowledge-check rubric**

Create `reference/appendix_a.md`:

```markdown
# Appendix A: PyTorch Foundation

## Source map

- Book: Appendix A, "Introduction to PyTorch"
- Official repository: `appendix-A`
- Local notebook 1: tensor shape, dtype, device, broadcasting, matrix
  multiplication, and autograd
- Local notebook 2: dataset, data loader, module, optimization, evaluation,
  checkpoint, and resume

## Commands

```bash
uv sync
uv run pytest
uv run jupyter lab
```

## Readiness check

Before chapter 1, explain without running code:

1. Why a tensor's shape is part of its meaning.
2. Why gradients accumulate unless they are cleared.
3. What `model.train()` and `model.eval()` change.
4. Why data and model parameters must share a device.
5. Which state is required to resume training rather than merely load weights.

Then modify the training workflow notebook to use a different batch size and
learning rate, predict the result, and compare the observed loss curve with the
prediction.

## Completion evidence

- Both Appendix A notebooks execute from clean kernels.
- All CPU tests pass.
- The toy model learns weight `2.0` and bias `0.5` within absolute tolerance
  `0.05`.
- A checkpoint restores model state, optimizer state, and the next epoch.
```

- [ ] **Step 5: Add the notebook to the manifest and verify the phase**

Apply the `NOTEBOOKS` manifest change recorded in Step 1, then run:

Run:

```bash
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
git diff --check
```

Expected: both notebooks execute, all unit tests pass, Ruff reports no issues,
and Git reports no whitespace errors.

- [ ] **Step 6: Commit the completed PyTorch foundation**

```bash
git add notebooks/appendix_a/02_training_workflow.ipynb tests/test_notebooks.py reference/appendix_a.md
git commit -m "learn: complete PyTorch foundation"
```

## Phase 1 Exit Gate

Do not write the chapter 1 plan until all of these statements are true:

1. `uv run pytest -v` passes on CPU or Apple MPS-capable development hardware.
2. Both committed notebooks execute from clean kernels.
3. The checkpoint test proves exact model and optimizer restoration.
4. The learner completes the readiness check in `reference/appendix_a.md`.
5. The learner approves the Appendix A recap and asks to continue to chapter 1.
