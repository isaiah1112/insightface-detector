# InsightFace Detector

A lightweight command-line tool for face detection, face embeddings, and
similarity matching built on [InsightFace](https://github.com/deepinsight/insightface).

`insightface-detect` detects faces in a single image or a directory, optionally
filters by confidence, compares detections against a reference face, saves
cropped faces, and writes JSON results.

## Quick start

```bash
uv sync
uv run insightface-detect path/to/image.jpg
```

Pass a directory to process every supported image and save crops:

```bash
uv run insightface-detect path/to/images -o output/faces --output-json results.json
```

## Highlights

- `buffalo_l` face detection by default, configurable with `--model-name`
- CoreML acceleration on Apple Silicon with automatic CPU fallback
- 5-point landmarks, optional age/gender, and optional embeddings
- Reference-face matching with cosine similarity
- Padded face crops and per-image JSON output
- Parallel image decoding with `--workers`; detection stays deterministic
- Embeddings omitted from JSON unless `--embeddings` is passed

## Where to go next

- [Installation](installation.md) covers environment setup and model downloads.
- [Usage](usage.md) documents every option, example workflows, and JSON output.
- [Architecture](architecture.md) explains how the pipeline fits together.
- [Development](development.md) covers tests, linting, docs, and CI.
- [Roadmap](roadmap.md) lists planned improvements.
