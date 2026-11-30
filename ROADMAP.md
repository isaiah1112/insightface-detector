# Roadmap: `insightface-detector`

A prioritized improvement plan based on a code review of the current `0.1.0` snapshot
(commit `48e019c`). Items are ordered by impact and risk. Each item lists the problem,
the evidence in the code, the recommended action, and acceptance criteria.

Legend: **P0** = correctness/packaging blockers, **P1** = high-impact performance/ML or
reliability, **P2** = usability/API polish, **P3** = engineering hygiene and docs.

---

## Project snapshot

- Small package: `detector.py` (model wrapper), `cli.py` (Click command + helpers),
  `visualize.py` (crop saving).
- Purpose: detect faces, extract embeddings, optionally match a reference face, save crops, emit JSON.
- Configurable model pack with a CoreML default and CPU fallback; decode-parallel input
  with sequential detection.
- Tests cover CLI, IO, detection helpers, similarity, and crop output; lint/type checks and
  GitHub Actions CI are configured.

---

## P0 — Correctness and packaging blockers

### P0.1 Add a `[build-system]` table to `pyproject.toml` — ✅ Done (Milestone A)
- **Problem:** `pyproject.toml` declares `[tool.setuptools.packages.find]` and
  `[tool.uv] package = true` but has no `[build-system]` section. The README’s
  `pip install -e .` path and any non-uv builder lack an explicit, reproducible backend.
- **Evidence:** `pyproject.toml` (no `[build-system]`).
- **Action:** Add:
  ```toml
  [build-system]
  requires = ["setuptools>=61"]
  build-backend = "setuptools.build_meta"
  ```
  (Or migrate fully to `hatchling` and drop the setuptools table.)
- **Acceptance:** `uv build` produces a wheel/sdist; a clean venv `pip install .` succeeds.

### P0.2 Ignore `.DS_Store`; verify egg-info is untracked — ✅ Done (Milestone A)
- **Problem:** `.DS_Store` was untracked noise. (`egg-info` was suspected committed, but
  `git ls-files` shows none tracked; it is already covered by `*.egg-info`.)
- **Evidence:** `git ls-files | grep -i egg-info` returns nothing.
- **Action:** Added `.DS_Store` to `.gitignore`.
- **Acceptance:** `git status` no longer reports `.DS_Store`.

### P0.3 Fix case-sensitive extension matching in `collect_images` — ✅ Done (Milestone A)
- **Problem:** Directory scans use lowercase glob patterns, so `IMG_0001.JPG` or
  `Photo.PNG` are silently skipped on Linux and (string-level) macOS globbing.
- **Evidence:** `cli.py:16` `supported_exts = ("*.jpg", "*.jpeg", ...)`, used at `cli.py:35-36`.
- **Action:** Filter on `Path.suffix.lower()` while walking the directory (optionally use
  `Path.iterdir()`/`rglob`), and keep a single `SUPPORTED_EXTS` set shared with `visualize.py`.
- **Acceptance:** New test: a directory containing `.JPG`, `.PNG`, `.Jpeg` is fully collected.

### P0.4 Avoid double image decode per image — ✅ Done (Milestone A)
- **Problem:** `detector.detect()` reads the file, then `save_face_images()` re-reads and
  re-decodes the same file. On large directories this doubles I/O and CPU decode cost.
- **Evidence:** `detector.py:31` and `visualize.py:12`.
- **Action:** Decode once, pass the `np.ndarray` (or the cropped regions) into the save
  function. Introduce a small `io.py` with `load_image(path) -> ndarray`.
- **Acceptance:** `save_face_images` accepts an in-memory image; benchmark shows one decode per file.

### P0.5 Fail loudly on crop write errors and collisions — ✅ Done (Milestone A)
- **Problem:** `cv2.imwrite`’s boolean return value is ignored, so failed writes (e.g.
  unsupported TIFF encode) pass silently. Crops from different directories that share a
  basename overwrite each other in `output_dir`.
- **Evidence:** `visualize.py:38-39`; filename built only from `os.path.basename` at `visualize.py:17`.
- **Action:** Raise/collect on `imwrite` returning `False`; disambiguate output names
  (e.g., include a short path hash or relative-path prefix). Add an `--overwrite` policy.
- **Acceptance:** A simulated write failure surfaces an error; two same-named inputs produce distinct crops.

---

## P1 — High-impact ML and performance

### P1.1 Use hardware acceleration (CoreML on Apple Silicon) — ✅ Done (Milestone B)
- **Problem:** The project advertises “for Apple Silicon” but defaults to
  `["CPUExecutionProvider"]`, leaving the Neural Engine/GPU unused.
- **Evidence:** `detector.py:19-20`; `pyproject.toml` description.
- **Action:** Default to `CoreMLExecutionProvider` when available with graceful fallback to
  CPU; expose `--providers` / `--device`. Consider the `onnxruntime-silicon` build and set
  `ctx_id=-1` for CPU (see P1.2). Document install matrix (`coreml` extra).
- **Acceptance:** On an M-series Mac, detection runs with CoreML EP and reports materially
  lower latency than CPU; CPU fallback still works.

### P1.2 Correct `ctx_id` semantics and model selection — ✅ Done (Milestone B)
- **Problem:** `ctx_id=0` means GPU device 0 in InsightFace; for CPU-only it should be `-1`.
  Model name `buffalo_l` and `det_size=(640, 640)` are hard-coded, so users cannot trade
  accuracy for speed (`buffalo_s/m/l`) or tune detector input size / `det_thresh`.
- **Evidence:** `detector.py:18-26`.
- **Action:** Default `ctx_id=-1`; add `--model-name`, `--det-size`, `--det-thresh`,
  and pass `allowed_modules` to skip unused models.
- **Acceptance:** CLI accepts model/size options; CPU path uses `ctx_id=-1` without warnings.

### P1.3 Skip unneeded models (`allowed_modules`) — ✅ Done (Milestone B)
- **Problem:** `app.get()` runs every buffalo_l sub-model (detection, recognition,
  gender/age, landmarks). Age/gender are frequently unused but still cost compute, and the
  stored `self.rec_model` is never actually used.
- **Evidence:** `detector.py:22-28`, `detector.py:35`; `rec_model` assigned but unreferenced.
- **Action:** Default `allowed_modules=["detection", "recognition"]`; only enable
  `genderage` when `--age-gender` is requested. Remove the dead `rec_model` attribute.
- **Acceptance:** Default run skips gender/age inference; dead attribute removed.

### P1.4 Reduce embedding payload size — ✅ Done (Milestone C)
- **Problem:** Every face’s 512-float embedding is emitted in JSON by default, inflating
  output by ~5–8 KB per face and raising privacy exposure for a “detection” tool.
- **Evidence:** `detector.py:49` always includes `embedding`; `cli.py:182` dumps everything.
- **Action:** Add `--embeddings / --no-embeddings` (default off unless `--target-face` or
  explicitly requested); optionally round or `--compact` output.
- **Acceptance:** Default JSON omits embeddings; opting in restores them; size drops accordingly.

### P1.5 Choose the reference face deterministically — ✅ Done (Milestone B)
- **Problem:** `get_embedding` uses `faces[0]`, i.e. arbitrary detection order, which can
  pick the wrong face from a multi-face reference image.
- **Evidence:** `detector.py:61-71`.
- **Action:** Select the largest-area face (or highest-scoring), and expose
  `--target-face-index` for explicit control.
- **Acceptance:** Multi-face reference test selects the largest face; index override works.

### P1.6 Batch and/or parallelize image processing — ✅ Done (Milestone C)
- **Problem:** Images were decoded and processed strictly one-by-one; a model is constructed
  per process.
- **Action:** Added `--workers` for bounded, ordered decode-ahead via a thread pool while
  detection stays sequential for thread-safety and deterministic results. Full batch
  detection was not pursued because the InsightFace API has no batch entry point and
  onnxruntime already threads internally; reusing a model across runs remains P3.5.
- **Acceptance:** `--workers N` yields identical results to sequential; covered by tests.

### P1.7 Preserve EXIF orientation and handle non-ASCII paths — ✅ Done (Milestone C)
- **Problem:** `cv2.imread` ignores EXIF rotation (sideways faces lower detection quality)
  and can fail on non-ASCII paths on some platforms.
- **Evidence:** `detector.py:31`, `detector.py:57`, `visualize.py:12`.
- **Action:** Decode via `np.fromfile` + `cv2.imdecode` (or Pillow `ImageOps.exif_transpose`),
  then normalize to BGR before inference.
- **Acceptance:** Rotated JPEGs are oriented correctly; non-ASCII path test passes.

---

## P2 — Usability and CLI/API polish

### P2.1 Add friendly error handling — ✅ Done (Milestone C)
- **Problem:** `ValueError` from detector/collector propagates as a traceback instead of a
  clean Click error.
- **Evidence:** `cli.py:149-154`, `detector.py:33/58/63`.
- **Action:** Catch expected errors and raise `click.ClickException`; add `--verbose` logging.
- **Acceptance:** Bad inputs print concise errors with non-zero exit and no traceback.

### P2.2 Reconsider `--max-faces` default and `--sort-by` validation — ✅ Done (Milestone C)
- **Problem:** `--max-faces` defaults to `1`, so a plain scan silently drops all but one face;
  `--sort-by similarity` without `--target-face` sorts on constant `0.0`.
- **Evidence:** `cli.py:129-135`, `cli.py:59-62`.
- **Action:** Default to “no limit”; require `--target-face` for `similarity` (or warn).
- **Acceptance:** Default run returns all faces; incompatible option combos error clearly.

### P2.3 Add `--recursive` directory traversal — ✅ Done (Milestone C)
- **Problem:** Directory input only scans the top level.
- **Evidence:** `cli.py:33-36`.
- **Action:** Add `-r/--recursive` using `Path.rglob`, with the shared extension filter.
- **Acceptance:** Nested directory tree is discovered with `-r`, ignored without it.

### P2.4 Type the face result and config — ✅ Done (Milestone D)
- **Problem:** Faces are untyped dicts with implicit keys shared across modules; easy to drift.
- **Evidence:** `detector.py:43-50`, `visualize.py:30-31`, `cli.py:59-62`.
- **Action:** Introduce a `@dataclass Face` (or `TypedDict`) and thread it through
  detect → filter → sort → save → serialize; add type hints and `mypy`/`ty` checks.
- **Acceptance:** Type checker passes; JSON serialization unchanged.

### P2.5 Vectorize similarity matching — ✅ Done (Milestone D)
- **Problem:** `filter_by_similarity` loops and recomputes `np.array`/norms per face.
- **Evidence:** `detector.py:11-14`, `detector.py:75-85`.
- **Action:** Stack embeddings and compute cosine similarity in one matrix operation; avoid
  mutating input dicts (return new records with `similarity`).
- **Acceptance:** Vectorized result matches per-pair cosine within float tolerance; no in-place mutation.

---

## P3 — Engineering hygiene, testing, and docs

### P3.1 Expand the test suite — ✅ Done (Milestone D)
- **Problem:** Only four CLI smoke tests exist; detection, cropping, similarity, sorting,
  filtering, and error paths are untested.
- **Evidence:** `tests/test_cli.py`.
- **Action:** Add unit tests with a fake `FaceAnalysis`/face object for `detect`,
  `get_embedding` (largest-face selection), `filter_by_similarity` (threshold boundary),
  `save_face_images` (padding clamp, filename, write failure), and `collect_images`
  (uppercase ext, glob, recursive, duplicates). Include small synthetic fixture images.
- **Acceptance:** Meaningful coverage of all modules; boundary tests for threshold and padding.

### P3.2 Add lint/format/type tooling and CI — ✅ Done (Milestone D)
- **Problem:** No linter/formatter/type checker, and no CI workflow.
- **Evidence:** `pyproject.toml` dev group only has `pytest`.
- **Action:** Add `ruff` (lint+format) and `mypy`/`ty` as dev deps; configure in
  `pyproject.toml`; add a GitHub Actions workflow running `ruff`, type checks, and
  `uv run pytest -q` on push/PR. Optionally add `pre-commit`.
- **Acceptance:** CI is green; `ruff check` and type checks pass locally.

### P3.3 Add dev extras and package metadata — ✅ Done (Milestone D)
- **Problem:** `LICENSE` exists but `pyproject.toml` has no `license`, classifiers, URLs, or
  optional extras; GPU/CoreML installs are undocumented.
- **Evidence:** `pyproject.toml`.
- **Action:** Add `license`, `classifiers`, project URLs, `[project.optional-dependencies]`
  (e.g., `coreml`, `gpu`), and document them.
- **Acceptance:** `uv build` metadata shows license/classifiers; extras install the right runtime.

### P3.4 Documentation pass — ✅ Done (Milestone D)
- **Problem:** README omits hardware acceleration, model/size selection, recursive input,
  embedding toggle, performance tips, model-download location (`INSIGHTFACE_HOME`/offline).
- **Evidence:** `README.md`.
- **Action:** Update usage/options, add a “Performance” and “Troubleshooting” section, and a
  short architecture overview matching the refactor.
- **Acceptance:** Docs cover every CLI option and the CoreML/CPU setup.

### P3.5 Model-load caching / startup latency — ◑ Partially done (Milestone D)
- The model cache location is now documented (`INSIGHTFACE_HOME`, `~/.insightface/models`),
  and the `InsightFaceDetector` library entry point can be reused within one process.
  Per-invocation CLI model loading remains a deliberate tradeoff for a short-lived command.
- **Problem:** Each invocation reloads `buffalo_l` (~hundreds of MB), dominating startup for
  one-off runs.
- **Evidence:** `detector.py:22-26`, `cli.py:153`.
- **Action:** Document/allow a persistent model cache dir; support a long-running library
  entry point so notebooks/services reuse a single `InsightFaceDetector`.
- **Acceptance:** Second run in the same process is fast; cache dir is configurable.

### P3.6 Zensical site and GitHub Pages — ✅ Done (Documentation)
- **Problem:** User documentation lived only in `README.md`, with no browsable
  site or hosted documentation for a public repository.
- **Evidence:** `README.md` was the only usage reference; no docs site config or
  Pages workflow existed.
- **Action:** Moved user docs into `docs/`, added `zensical.toml` with the
  classic theme, a `docs` dependency group, and `.github/workflows/docs.yml` to
  build strictly and deploy to GitHub Pages on pushes to `main`. The site was
  initially built with MkDocs Material and migrated to Zensical, its successor.
- **Acceptance:** `uv run --group docs zensical build --clean` succeeds; Pages
  workflow publishes the site after Pages uses "GitHub Actions" as its source.

---

## Suggested milestones

1. **Milestone A (P0):** packaging (`[build-system]`, untrack egg-info), extension fix,
   single-decode, write-error/collision handling.
2. **Milestone B (P1 core):** CoreML/provider + `ctx_id` fix, model/det_size options,
   `allowed_modules`, largest-face selection.
3. **Milestone C (P1/P2):** embedding toggle, batching/workers, EXIF/unicode IO, CLI errors,
   `max-faces`/`sort-by` semantics, recursive input.
4. **Milestone D (P3):** typed results + vectorized similarity, expanded tests, CI/lint/types,
   packaging metadata and docs.

Each milestone should ship with tests and pass `uv run pytest -q` (and the new lint/type gates).
