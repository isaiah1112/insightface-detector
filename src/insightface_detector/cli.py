import contextlib
import glob
import hashlib
import json
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import click

from .detector import DEFAULT_MODEL, InsightFaceDetector
from .io import IMAGE_EXTENSIONS, load_image
from .visualize import save_face_images


def collect_images(paths, recursive=False):
    """Return a sorted list of unique image paths from files, dirs or globs."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [os.fspath(paths)]

    images = []
    seen = set()

    for raw_path in paths:
        path = os.fspath(raw_path)

        if glob.has_magic(path):
            matches = sorted(glob.glob(path))
            if not matches:
                raise ValueError(f"No images matched the glob pattern: {path}")
            for match in matches:
                images.extend(collect_images([match], recursive=recursive))
            continue

        if os.path.isfile(path):
            candidates = [path]
        elif os.path.isdir(path):
            candidates = []
            if recursive:
                for root, _dirs, names in os.walk(path):
                    for name in names:
                        if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                            candidates.append(os.path.join(root, name))
            else:
                for name in os.listdir(path):
                    full = os.path.join(path, name)
                    if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS and os.path.isfile(full):
                        candidates.append(full)
        else:
            raise ValueError(f"Input path is neither a file nor directory: {path}")

        for candidate in sorted(candidates):
            if candidate not in seen:
                seen.add(candidate)
                images.append(candidate)

    return sorted(images)


def _unique_base_names(paths):
    """Map each path to a filename stem, disambiguating duplicate basenames."""
    counts = {}
    for path in paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        counts[stem] = counts.get(stem, 0) + 1

    bases = {}
    for path in paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        if counts[stem] > 1:
            digest = hashlib.sha1(os.path.abspath(path).encode("utf-8")).hexdigest()[:8]
            stem = f"{stem}_{digest}"
        bases[path] = stem
    return bases


def _iter_images(paths, workers=1):
    """Yield (path, image) in order, decoding ahead with a bounded thread pool."""
    if workers <= 1:
        for path in paths:
            yield path, load_image(path)
        return

    with ThreadPoolExecutor(max_workers=workers) as executor:
        iterator = iter(paths)
        pending = deque()

        def schedule():
            path = next(iterator, None)
            if path is None:
                return False
            pending.append((path, executor.submit(load_image, path)))
            return True

        for _ in range(workers * 2):
            if not schedule():
                break

        while pending:
            path, future = pending.popleft()
            yield path, future.result()
            schedule()


def _process_image(
    detector,
    image,
    *,
    target_embedding,
    min_score,
    match_threshold,
    sort_by,
    max_faces,
    include_embeddings,
):
    faces = detector.detect_image(image)
    faces = [face for face in faces if face["score"] >= min_score]

    if target_embedding is not None:
        faces = detector.filter_by_similarity(
            faces,
            target_embedding,
            threshold=match_threshold,
        )

    if sort_by == "score":
        faces.sort(key=lambda face: face["score"], reverse=True)
    elif sort_by == "similarity":
        faces.sort(key=lambda face: face.get("similarity", 0.0), reverse=True)

    if max_faces is not None:
        faces = faces[:max_faces]

    if not include_embeddings:
        for face in faces:
            face.pop("embedding", None)

    return faces


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="insightface-detector", prog_name="insightface-detect")
@click.argument("image", nargs=-1, type=click.Path(exists=True, readable=True, path_type=str))
@click.option(
    "-o",
    "--output",
    type=click.Path(file_okay=False, path_type=str),
    default=None,
    help="Directory to save detected face images.",
)
@click.option(
    "-f",
    "--image-format",
    type=click.Choice(["jpg", "png", "bmp", "tiff"], case_sensitive=False),
    default="jpg",
    show_default=True,
    help="Image format for saved faces.",
)
@click.option(
    "-p",
    "--padding",
    type=click.IntRange(min=0),
    default=250,
    show_default=True,
    help="Padding around each face crop in pixels.",
)
@click.option(
    "--min-score",
    type=click.FloatRange(0.0, 1.0),
    default=0.0,
    show_default=True,
    help="Minimum detection confidence score (0.0-1.0).",
)
@click.option(
    "--model-name",
    default=DEFAULT_MODEL,
    show_default=True,
    help="InsightFace model pack (for example buffalo_s, buffalo_m, buffalo_l).",
)
@click.option(
    "--det-size",
    nargs=2,
    type=click.IntRange(min=16),
    default=(640, 640),
    show_default=True,
    help="Detector input size as WIDTH HEIGHT.",
)
@click.option(
    "--det-thresh",
    type=click.FloatRange(0.0, 1.0),
    default=0.5,
    show_default=True,
    help="Detector confidence threshold.",
)
@click.option(
    "--providers",
    default=None,
    help=(
        "Comma-separated ONNX Runtime providers, for example "
        "CoreMLExecutionProvider,CPUExecutionProvider. Defaults to CoreML with "
        "CPU fallback when available."
    ),
)
@click.option(
    "--ctx-id",
    type=int,
    default=None,
    help="ONNX Runtime device id; -1 forces CPU. Defaults to auto based on providers.",
)
@click.option(
    "--age-gender/--no-age-gender",
    default=False,
    show_default=True,
    help="Also run the age/gender model.",
)
@click.option(
    "--target-face",
    type=click.Path(exists=True, readable=True, path_type=str),
    default=None,
    help="Path to a reference face image to match.",
)
@click.option(
    "--target-face-index",
    type=click.IntRange(min=0),
    default=None,
    help="Index of the face to use in the target image (default: largest face).",
)
@click.option(
    "--match-threshold",
    type=click.FloatRange(0.0, 1.0),
    default=0.45,
    show_default=True,
    help="Cosine similarity threshold for target face matching.",
)
@click.option(
    "-j",
    "--output-json",
    type=click.Path(dir_okay=False, path_type=str),
    default=None,
    help="Path to save JSON results.",
)
@click.option(
    "--sort-by",
    type=click.Choice(["score", "similarity"], case_sensitive=False),
    default=None,
    help="Sort detected faces by score or similarity.",
)
@click.option(
    "--max-faces",
    type=click.IntRange(min=1),
    default=None,
    help="Maximum number of faces to keep per image after sorting (default: no limit).",
)
@click.option(
    "--embeddings/--no-embeddings",
    default=False,
    show_default=True,
    help="Include face embeddings in JSON output.",
)
@click.option(
    "--workers",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Threads used to decode images ahead of detection.",
)
@click.option(
    "-r",
    "--recursive",
    is_flag=True,
    help="Recurse into subdirectories of directory inputs.",
)
@click.option(
    "-v",
    "--verbose",
    is_flag=True,
    help="Show full tracebacks on errors.",
)
@click.option(
    "--overwrite/--no-overwrite",
    default=True,
    show_default=True,
    help="Overwrite existing face crop files in the output directory.",
)
def main(
    image,
    output,
    image_format,
    padding,
    min_score,
    model_name,
    det_size,
    det_thresh,
    providers,
    ctx_id,
    age_gender,
    target_face,
    target_face_index,
    match_threshold,
    output_json,
    sort_by,
    max_faces,
    embeddings,
    workers,
    recursive,
    verbose,
    overwrite,
):
    """InsightFace-based face detection."""
    input_images = collect_images(image, recursive=recursive)
    if not input_images:
        raise click.ClickException("No images found in input path.")

    if sort_by == "similarity" and not target_face:
        raise click.ClickException("--sort-by similarity requires --target-face.")

    provider_list = None
    if providers:
        provider_list = [item.strip() for item in providers.split(",") if item.strip()]
        if not provider_list:
            raise click.ClickException("No valid ONNX Runtime providers were given.")

    try:
        detector = InsightFaceDetector(
            model_name=model_name,
            det_size=tuple(det_size),
            det_thresh=det_thresh,
            providers=provider_list,
            ctx_id=ctx_id,
            include_genderage=age_gender,
        )
        target_embedding = (
            detector.get_embedding(target_face, face_index=target_face_index) if target_face else None
        )
    except (ValueError, RuntimeError, OSError) as exc:
        if verbose:
            raise
        raise click.ClickException(str(exc)) from exc

    all_results = {}
    base_names = _unique_base_names(input_images)

    try:
        images = _iter_images(input_images, workers)
        if sys.stdout.isatty():
            progress = click.progressbar(images, length=len(input_images), label="Processing images")
        else:
            progress = contextlib.nullcontext(images)

        with progress as bar:
            for img_path, image_array in bar:
                try:
                    faces = _process_image(
                        detector,
                        image_array,
                        target_embedding=target_embedding,
                        min_score=min_score,
                        match_threshold=match_threshold,
                        sort_by=sort_by,
                        max_faces=max_faces,
                        include_embeddings=embeddings,
                    )
                except (ValueError, RuntimeError) as exc:
                    if verbose:
                        raise
                    raise click.ClickException(f"{img_path}: {exc}") from exc

                all_results[img_path] = faces

                if output:
                    os.makedirs(output, exist_ok=True)
                    try:
                        save_face_images(
                            image=image_array,
                            faces=faces,
                            output_dir=output,
                            image_format=image_format,
                            padding=padding,
                            base_name=base_names[img_path],
                            overwrite=overwrite,
                        )
                    except (OSError, RuntimeError, ValueError) as exc:
                        if verbose:
                            raise
                        raise click.ClickException(f"{img_path}: {exc}") from exc
    except (ValueError, RuntimeError, OSError) as exc:
        if verbose:
            raise
        raise click.ClickException(str(exc)) from exc

    if output_json:
        with open(output_json, "w") as f:
            json.dump(all_results, f, indent=2)

    if not output and not output_json:
        click.echo(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
