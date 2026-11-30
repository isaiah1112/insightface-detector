# Development

## Environment

This repository uses `uv` and a project-local `.venv`. Sync dependencies from
the repository root:

```bash
uv sync --group dev
```

## Tests, lint, and types

```bash
uv run pytest -q
uv run ruff check .
uv run mypy
```

Tests use synthetic images and fakes for `FaceAnalysis`, so they do not require
model downloads. Add a regression test with every behavior change.

## Documentation

```bash
uv sync --group docs
uv run --group docs zensical serve
uv run --group docs zensical build --clean
```

Zensical requires Python 3.11 or newer. `zensical serve` runs a live preview at
`http://localhost:8000`. The built site is written to `site/`, which is ignored
by git. The build is strict (`strict = true` in `zensical.toml`), so broken
links or invalid configuration fail the command.

## Continuous integration

- `.github/workflows/ci.yml` runs `ruff`, `mypy`, and `pytest` on every push
  and pull request.
- `.github/workflows/docs.yml` builds the Zensical site and deploys it to GitHub
  Pages on pushes to `main`. Pull requests build the site without deploying.

## Conventions

- Keep modules focused: IO, detection, rendering, and CLI concerns stay separate.
- Prefer small pure helpers for provider resolution and filtering so they are
  unit-testable without loading a model.
- Update `README.md`, this documentation tree, and `ROADMAP.md` together with
  behavior changes.

## Packaging

```bash
uv build
```

Builds an sdist and wheel from the `src/` layout. The project metadata, extras,
and console script live in `pyproject.toml`.
