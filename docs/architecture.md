# Architecture

The package is a thin, testable wrapper around InsightFace. Each module owns one
stage of the pipeline.

## Pipeline

1. **Collect inputs** (`cli.py`): expand files or directories into image paths,
   filtering by extension case-insensitively and optionally recursing.
2. **Decode** (`io.py`): read bytes with `np.fromfile` and decode with
   `cv2.imdecode`, which applies EXIF orientation and handles non-ASCII paths.
3. **Detect** (`detector.py`): run `FaceAnalysis` once per input and normalize
   results into `Face` records.
4. **Filter and sort** (`detector.py`): apply `--min-score`, optional
   similarity matching, sorting, and `--max-faces`.
5. **Save crops** (`visualize.py`): clamp padded boxes to the image and write
   files with `cv2.imwrite`, failing loudly on write errors.
6. **Serialize** (`cli.py`): emit JSON per image or to `--output-json`.

## Modules

| Module | Responsibility |
| --- | --- |
| `cli.py` | Click command, input discovery, option validation, output, errors. |
| `io.py` | Image loading and the shared extension list. |
| `detector.py` | Model lifecycle, provider resolution, detection, embeddings, similarity. |
| `models.py` | The `Face` result type. |
| `visualize.py` | Padded crop rendering and file naming. |

## Design notes

- **Decode once.** `cli.py` passes the decoded array to detection and crop
  saving, avoiding a second read and decode per image.
- **Provider fallback.** `resolve_providers` prefers CoreML on macOS and falls
  back to CPU; `resolve_ctx_id` maps CPU to `-1` as InsightFace expects.
- **Skip unused models.** `allowed_modules` enables detection and recognition,
  adding `genderage` only when requested.
- **Deterministic detection.** Detection runs sequentially; `--workers` only
  parallelizes decoding through a bounded, ordered thread pool.
- **Typed results.** Faces are `TypedDict` records, so keys stay consistent
  across detection, filtering, cropping, and JSON output.
- **Vectorized similarity.** Reference matching computes all cosine similarities
  in one matrix product, ignores zero-norm vectors, and never mutates inputs.
- **Predictable errors.** Expected failures become `click.ClickException`;
  `--verbose` preserves the traceback.

## Data model

A `Face` contains `bbox`, `landmarks`, `score`, `age`, `gender`, `embedding`,
and (when matched) `similarity`. JSON consumers can rely on these keys, with
`embedding` present only when requested.
