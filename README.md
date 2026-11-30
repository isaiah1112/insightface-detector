# InsightFace Detector

A lightweight CLI for face detection, face embeddings, and similarity matching
built on [InsightFace](https://github.com/deepinsight/insightface).

## Quick start

```bash
uv sync
uv run insightface-detect path/to/image.jpg
```

Pass a directory instead of a file to scan it. Add `-r` for subdirectories,
`-o` to save crops, and `-j` to write a JSON report.

## Features

- `buffalo_l` face detection by default, configurable with `--model-name`
- CoreML acceleration on Apple Silicon with automatic CPU fallback
- 5-point landmarks, optional age/gender, and optional embeddings
- Reference-face matching with cosine similarity
- Padded face crops and per-image JSON output
- Parallel image decoding with `--workers`; detection stays deterministic
- Embeddings omitted from JSON unless `--embeddings` is passed

## Documentation

Full documentation lives in [`docs/`](docs/index.md) and is built with
[Zensical](https://zensical.org/). The site is deployed to GitHub Pages from
`.github/workflows/docs.yml` when changes land on `main`.

- [Installation](docs/installation.md) — environment setup, GPU extra, model files
- [Usage](docs/usage.md) — every option, examples, JSON output, troubleshooting
- [Architecture](docs/architecture.md) — modules, pipeline, and design notes
- [Development](docs/development.md) — tests, linting, docs preview, and CI
- [Roadmap](docs/roadmap.md) — completed milestones and next steps

## Development

```bash
uv sync --group dev
uv run pytest -q
uv run ruff check .
uv run mypy
```

See [Development](docs/development.md) for documentation builds and CI details.

## License

MIT. See [LICENSE](LICENSE).
