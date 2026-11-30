from __future__ import annotations

import os

import cv2
import numpy as np

from .io import IMAGE_EXTENSIONS, load_image
from .models import Face

VALID_EXTS = {ext.lstrip(".") for ext in IMAGE_EXTENSIONS}


def save_face_images(
    image,
    faces: list[Face],
    output_dir,
    image_format="jpg",
    padding=0,
    base_name=None,
    overwrite=True,
) -> list[str]:
    """Save one cropped file per face.

    ``image`` may be an in-memory BGR array (preferred, avoids a second decode)
    or a path to an image file. ``base_name`` overrides the filename stem; when
    omitted it is derived from the image path. Returns the written file paths.
    """
    if image_format.lower() not in VALID_EXTS:
        raise ValueError(f"Invalid image format: {image_format}")

    if isinstance(image, np.ndarray):
        img = image
        source = base_name or "image"
    else:
        img = load_image(image)
        source = base_name or os.path.splitext(os.path.basename(os.fspath(image)))[0]

    height, width = img.shape[:2]
    written: list[str] = []

    for idx, face in enumerate(faces):
        x1, y1, x2, y2 = face["bbox"]

        x1p = max(0, x1 - padding)
        y1p = max(0, y1 - padding)
        x2p = min(width, x2 + padding)
        y2p = min(height, y2 + padding)

        crop = img[y1p:y2p, x1p:x2p]

        score = face.get("score", 0.0)
        sim = face.get("similarity")

        if sim is not None:
            filename = f"{source}_face_{idx}_score-{score:.3f}_sim-{sim:.3f}.{image_format}"
        else:
            filename = f"{source}_face_{idx}_score-{score:.3f}.{image_format}"

        path = os.path.join(output_dir, filename)
        if not overwrite and os.path.exists(path):
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")
        if not cv2.imwrite(path, crop):
            raise RuntimeError(f"Failed to write face crop: {path}")
        written.append(path)

    return written
