# Build an LLM From Scratch: Learning Project Design

Date: 2026-07-31

## Purpose

Work through Sebastian Raschka's *Build a Large Language Model (From Scratch)*
in full, including the main chapters and relevant appendices. The project should
produce both a deep understanding of each component and a reusable, tested
PyTorch implementation of a GPT-style language model.

The learner is comfortable with Python but new to PyTorch and prefers extended
deep-dive sessions. The official
[`rasbt/LLMs-from-scratch`](https://github.com/rasbt/LLMs-from-scratch)
repository is a checkpoint and verification source, not a source to copy before
attempting the work.

## Learning Method

Each deep-dive session follows this loop:

1. Explain the concept and relevant mathematics.
2. Predict outputs, behavior, and tensor shapes before running code.
3. Implement the concept in a guided notebook.
4. Inspect intermediate tensors and gradients.
5. Extract durable logic into the Python package.
6. Verify it with focused automated tests.
7. Complete the corresponding exercises before checking official solutions.
8. Record a concise recap and create a checkpoint commit.

PyTorch is introduced through a focused pass over appendix A, then reinforced
where each concept appears in the main chapters.

## Repository Structure

```text
.
├── notebooks/
│   ├── appendix_a/
│   ├── ch01/
│   ├── ch02/
│   ├── ch03/
│   ├── ch04/
│   ├── ch05/
│   ├── ch06/
│   └── ch07/
├── exercises/
├── src/build_llm/
├── tests/
├── configs/
├── runners/
│   ├── kaggle/
│   └── colab/
├── reference/
├── data/
├── checkpoints/
└── docs/
```

Notebooks are the teaching surface. Reusable logic belongs in
`src/build_llm/`, and important behavior must not exist only in notebooks.
Exercises remain separate from their solutions. `reference/` maps milestones
to relevant book pages and official repository files without vendoring the
official implementation.

Datasets, downloaded model weights, and generated checkpoints are excluded
from Git unless a small fixture is deliberately committed for a test.

## Curriculum and Milestones

### 1. PyTorch foundation

Cover tensors, shapes, broadcasting, modules, datasets and data loaders,
automatic differentiation, optimizers, training and evaluation modes, devices,
and serialization.

### 2. Chapter 1: LLM foundations

Build a precise mental model of language modeling, transformers, pretraining,
fine-tuning, and the GPT architecture.

### 3. Chapter 2: Text data

Implement tokenization, token IDs, special tokens, byte-pair encoding usage,
sliding-window datasets, token embeddings, and positional embeddings.

### 4. Chapter 3: Attention

Derive and implement simple self-attention, trainable self-attention, causal
masking, dropout, and multi-head attention.

### 5. Chapter 4: GPT

Implement layer normalization, GELU, feed-forward networks, residual
connections, transformer blocks, the complete GPT model, and autoregressive
generation.

### 6. Chapter 5: Pretraining

Implement cross-entropy loss, evaluation, a resumable training loop, decoding
strategies, checkpoint management, and loading compatible pretrained GPT-2
weights.

### 7. Chapter 6: Classification fine-tuning

Prepare the dataset, add a classification head, fine-tune selected layers, and
evaluate a spam classifier.

### 8. Chapter 7: Instruction fine-tuning

Prepare instruction data, collate variable-length batches, fine-tune the model,
generate responses, and evaluate results.

### 9. Appendices D and E

Add selected training-loop improvements and implement parameter-efficient
fine-tuning with LoRA.

Each milestone produces a working notebook, reusable code where applicable,
automated tests, completed exercises, a learning recap, and a checkpoint commit.

## Package Boundaries

The initial package is divided by stable responsibility:

- `data`: tokenization, datasets, batch construction, and input validation.
- `nn`: attention, normalization, feed-forward, and transformer components.
- `model`: GPT configuration, composition, forward pass, and weight loading.
- `generation`: autoregressive decoding and sampling strategies.
- `training`: losses, optimization, evaluation, checkpointing, and metrics.
- `finetuning`: classification and instruction-tuning workflows.
- `runtime`: device selection, reproducibility, precision, and environment
  reporting.

These are conceptual boundaries. Files will be introduced only when the
curriculum reaches them; the project will not scaffold unused abstractions.

## Execution Environments

Development, notebooks, unit tests, and tiny smoke runs execute in the current
workspace. Full training initially executes on Kaggle. The learner's
4090-class GPU PC will become the preferred training environment after remote
access is configured. Google Colab is a fallback.

All environments invoke the same package entry points and configuration files.
Kaggle and Colab notebooks are thin launchers, not independent implementations.
No model or training logic is duplicated per platform.

The runtime supports these device backends:

1. NVIDIA CUDA for full training.
2. Apple MPS for compatible local experiments.
3. CPU as the universal fallback and deterministic test target.

Hardware-specific optimizations are capabilities rather than assumptions.
CUDA runs use mixed precision, preferring `bfloat16` when the selected GPU
supports it and falling back to `float16` otherwise. Configuration controls
batch size, gradient accumulation, compilation, data-loader workers, and other
performance settings. Unsupported options fail clearly or fall back with a
logged explanation.

## Training and Portability

A single training command accepts a versioned configuration that defines:

- model architecture;
- dataset and split;
- optimizer and scheduler;
- batch size and gradient accumulation;
- precision and device policy;
- evaluation and checkpoint intervals;
- random seed;
- output location;
- resume checkpoint.

Every resumable checkpoint contains model, optimizer, scheduler, gradient
scaler when applicable, training progress, random-number-generator state, and
the resolved configuration. A resumed job must continue from the next training
step without silently restarting or changing its experiment definition.

Before a remote GPU job is submitted, a small local smoke configuration checks
imports, a forward and backward pass, evaluation, checkpoint writing, and
checkpoint resume.

## Kaggle and Colab Integration

The Kaggle runner packages the repository, submits a GPU-enabled kernel,
monitors its status and logs, and downloads declared outputs. Authentication
uses the Kaggle CLI's browser-based OAuth flow. Credentials and generated token
files remain outside the repository and must never appear in logs or notebooks.

The Colab launcher installs the package from the project source, mounts or
downloads explicitly configured data, invokes the same training command, and
persists checkpoints to user-controlled storage.

Remote submission is explicit. Tests and ordinary notebook execution must not
accidentally consume cloud GPU quota.

## Verification Strategy

Tests grow with the curriculum and cover:

- expected values for small hand-computable tensor operations;
- input, intermediate, and output tensor shapes;
- causal-mask correctness and absence of future-token influence;
- deterministic behavior under fixed seeds where PyTorch permits it;
- finite outputs, losses, and gradients;
- gradient flow through trainable parameters;
- parameter counts and weight tying where configured;
- generation constraints and sampling edge cases;
- checkpoint round trips and exact resume position;
- small end-to-end overfitting and training-loss reduction;
- serialization portability across supported devices.

GPU-specific tests are marked separately. Core correctness tests must pass on
CPU. Before costly training, the selected GPU environment runs a device and
mixed-precision smoke test.

## Errors, Observability, and Reproducibility

Public interfaces validate dimensions, context length, vocabulary bounds,
configuration compatibility, and required files. Error messages identify the
invalid value and the expected constraint.

Every training run records:

- resolved configuration and Git revision;
- Python, PyTorch, CUDA, and device information;
- parameter count and trainable parameter count;
- memory use and tokens processed per second;
- training and validation losses;
- evaluation outputs;
- checkpoint locations and resume provenance.

Random seeds are applied to Python and PyTorch. Deterministic algorithms may be
enabled for diagnostic runs, with the performance cost documented.

## Scope

The required scope is the seven main chapters plus the PyTorch foundation and
appendices D and E. Bonus architectures, distributed multi-GPU training,
web interfaces, production serving, and large-scale dataset engineering are
outside the initial scope. They may be considered only after the core
curriculum is complete.

## Completion Criteria

The project is complete when:

1. All curriculum milestones and exercises have been attempted and reviewed.
2. The reusable GPT implementation passes the full CPU test suite.
3. GPU smoke tests pass in at least one CUDA environment.
4. A small model can be pretrained, saved, resumed, and used for generation.
5. Classification and instruction-fine-tuning workflows run end to end.
6. A fresh environment can reproduce documented results from committed
   configurations.
7. The learner can explain the data flow and tensor shapes from raw text to
   generated tokens.
