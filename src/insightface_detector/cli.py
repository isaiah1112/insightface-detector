import glob
import hashlib
import json
import os

import click

from .detector import DEFAULT_MODEL, InsightFaceDetector
from .io import IMAGE_EXTENSIONS, load_image
from .visualize import save_face_images


def collect_images(paths):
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
                images.extend(collect_images([match]))
            continue

        if os.path.isfile(path):
            candidates = [path]
        elif os.path.isdir(path):
            candidates = []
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


def _process_image(detector, image, *, target_embedding, min_score, match_threshold, sort_by, max_faces):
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
    default=1,
    show_default=True,
    help="Maximum number of faces to keep per image after sorting.",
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
    overwrite,
):
    """InsightFace-based face detection."""
    input_images = collect_images(image)
    if not input_images:
        raise click.ClickException("No images found in input path.")

    provider_list = None
    if providers:
        provider_list = [item.strip() for item in providers.split(",") if item.strip()]
        if not provider_list:
            raise click.ClickException("No valid ONNX Runtime providers were given.")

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
    all_results = {}
    base_names = _unique_base_names(input_images)

    with click.progressbar(input_images, label="Processing images") as bar:
        for img_path in bar:
            image_array = load_image(img_path)
            faces = _process_image(
                detector,
                image_array,
                target_embedding=target_embedding,
                min_score=min_score,
                match_threshold=match_threshold,
                sort_by=sort_by,
                max_faces=max_faces,
            )
            all_results[img_path] = faces

            if output:
                os.makedirs(output, exist_ok=True)
                save_face_images(
                    image=image_array,
                    faces=faces,
                    output_dir=output,
                    image_format=image_format,
                    padding=padding,
                    base_name=base_names[img_path],
                    overwrite=overwrite,
                )

    if output_json:
        with open(output_json, "w") as f:
            json.dump(all_results, f, indent=2)

    if not output and not output_json:
        click.echo(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
