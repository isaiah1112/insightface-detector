# Usage

```text
insightface-detect IMAGE [OPTIONS]
```

`IMAGE` is either a single image file or a directory of images. Directory inputs
are scanned case-insensitively for `.jpg`, `.jpeg`, `.png`, `.bmp`, and `.tiff`;
add `-r/--recursive` to include subdirectories.

## Options

| Option | Description |
| --- | --- |
| `--version` | Show the installed version and exit. |
| `-o, --output DIRECTORY` | Save detected face crops to a directory. |
| `-f, --image-format FORMAT` | Crop format: `jpg`, `png`, `bmp`, or `tiff`. |
| `-p, --padding INTEGER` | Padding around each crop, in pixels. |
| `--min-score FLOAT` | Minimum detection confidence, from `0.0` to `1.0`. |
| `--model-name TEXT` | Model pack: `buffalo_s`, `buffalo_m`, or `buffalo_l`. |
| `--det-size WIDTH HEIGHT` | Detector input size (default `640 640`). |
| `--det-thresh FLOAT` | Detector confidence threshold (default `0.5`). |
| `--providers TEXT` | Comma-separated ONNX Runtime providers. |
| `--ctx-id INTEGER` | Device id; `-1` forces CPU. |
| `--age-gender / --no-age-gender` | Also run the age/gender model. |
| `--target-face PATH` | Reference face image to match against. |
| `--target-face-index INTEGER` | Face to use in the target image (default: largest). |
| `--match-threshold FLOAT` | Cosine similarity threshold for matching. |
| `-j, --output-json FILE` | Write JSON results to a file. |
| `--sort-by` | Sort by `score` or `similarity`. |
| `--max-faces INTEGER` | Keep at most N faces per image after sorting. |
| `--embeddings / --no-embeddings` | Include embeddings in JSON (default: off). |
| `--workers INTEGER` | Threads used to decode images ahead of detection (default `1`). |
| `-r, --recursive` | Recurse into subdirectories of directory inputs. |
| `-v, --verbose` | Show full tracebacks on errors. |
| `--overwrite / --no-overwrite` | Overwrite existing crop files (default: overwrite). |
| `-h, --help` | Show help text. |

## Examples

### Detect faces and print JSON to stdout

```bash
insightface-detect images/sample.jpg
```

### Detect faces in a directory and save crops

```bash
insightface-detect images/ -o output/faces
```

### Save crops in PNG format with custom padding

```bash
insightface-detect images/sample.jpg \
  --output output/faces \
  --image-format png \
  --padding 300
```

### Filter by confidence and match against a reference face

```bash
insightface-detect images/sample.jpg \
  --min-score 0.5 \
  --target-face reference.jpg \
  --match-threshold 0.6 \
  --sort-by similarity \
  --max-faces 3
```

### Save a JSON report

```bash
insightface-detect images/sample.jpg \
  --output output/faces \
  --output-json results.json
```

## Similarity matching

With `--target-face`, the CLI embeds the reference image and keeps detections
whose cosine similarity meets `--match-threshold` (default `0.45`). By default
the largest face in the reference image is used; choose another face with
`--target-face-index`. `--sort-by similarity` requires `--target-face`, and
`similarity` is written only for faces that match.

## JSON output

The output contains one entry per input image. Each detected face includes:

```json
[
  {
    "bbox": [x1, y1, x2, y2],
    "landmarks": [[x, y], [x, y], [x, y], [x, y], [x, y]],
    "score": 0.99,
    "age": null,
    "gender": null,
    "similarity": 0.83
  }
]
```

- `bbox` is the detected face bounding box.
- `landmarks` is the detector's 5-point landmark list when available.
- `score` is the InsightFace detection confidence.
- `similarity` appears only for matches when `--target-face` is used.
- `embedding` is omitted unless `--embeddings` is passed.

## Performance and hardware acceleration

On Apple Silicon the CLI prefers `CoreMLExecutionProvider` and falls back to CPU
automatically. For faster throughput at lower accuracy, use a smaller model
(`buffalo_s`) and/or a smaller `--det-size`. Age/gender inference is skipped
unless `--age-gender` is passed.

Decode ahead of detection with `--workers N` when reading many files. Detection
stays sequential for deterministic, thread-safe results.

Override acceleration explicitly with `--providers`, for example:

```bash
insightface-detect images/sample.jpg --providers CPUExecutionProvider --ctx-id -1
```

## Troubleshooting

- If CoreML is unavailable or fails, force CPU with
  `--providers CPUExecutionProvider --ctx-id -1`.
- Model downloads happen on first use under `~/.insightface/models`; set
  `INSIGHTFACE_HOME` to change the location.
- For directory inputs, crops from different folders that share a basename get
  distinct output names.
- Errors are reported as concise CLI messages with a non-zero exit code. Add
  `-v/--verbose` for a full traceback.
