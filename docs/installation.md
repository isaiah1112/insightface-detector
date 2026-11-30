# Installation

## Requirements

- Python 3.10 or newer
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- `onnxruntime`; GPU users install `onnxruntime-gpu` through the `gpu` extra

## Using uv

```bash
uv sync
```

This creates `.venv` in the repository and installs the package plus runtime
dependencies declared in `pyproject.toml`.

Run the CLI through uv so it uses the project environment:

```bash
uv run insightface-detect --help
```

## Using pip

```bash
pip install -e .
```

Use `pip install .` for a non-editable install from a checkout.

## Development and documentation dependencies

```bash
uv sync --group dev
uv sync --group docs
```

The `dev` group contains `pytest`, `ruff`, and `mypy`. The `docs` group contains
Zensical, used to build the published documentation (requires Python 3.11+).

## GPU inference

Install the GPU extra and select a CUDA provider:

```bash
uv sync --extra gpu
uv run insightface-detect image.jpg --providers CUDAExecutionProvider --ctx-id 0
```

On Apple Silicon the default provider list already prefers CoreML and falls back
to CPU. Pass `--providers CPUExecutionProvider --ctx-id -1` to force CPU.

## Model files

InsightFace downloads model packs on first use and caches them under
`~/.insightface/models`. Set `INSIGHTFACE_HOME` to relocate the cache for
offline or CI runs:

```bash
INSIGHTFACE_HOME=/path/to/models uv run insightface-detect image.jpg
```
