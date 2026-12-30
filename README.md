# Build an LLM From Scratch

A notebook-led, test-backed implementation following Sebastian Raschka's
*Build a Large Language Model (From Scratch)*.

## Setup

```bash
uv sync
uv run python -m ipykernel install \
  --prefix .venv \
  --name build-llm \
  --display-name "Build LLM (.venv)"
uv run pytest
uv run jupyter lab
```

Implementation code lives in `src/build_llm`, guided work in `notebooks`, and
independent attempts in `exercises`.
