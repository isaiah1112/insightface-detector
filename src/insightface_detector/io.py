from __future__ import annotations

import os
from typing import Union

import cv2
import numpy as np

PathLike = Union[str, os.PathLike]

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")


def load_image(path: PathLike) -> np.ndarray:
    """Load an image as a BGR array.

    Uses ``np.fromfile`` + ``cv2.imdecode`` so non-ASCII filesystem paths work.
    ``cv2.imdecode`` also applies EXIF orientation for JPEG input.
    """
    source = os.fspath(path)
    try:
        data = np.fromfile(source, dtype=np.uint8)
    except OSError as exc:
        raise ValueError(f"Could not read image: {source}") from exc

    if data.size == 0:
        raise ValueError(f"Could not read image: {source}")

    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {source}")
    return img
