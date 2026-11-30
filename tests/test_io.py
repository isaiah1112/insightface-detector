import cv2
import numpy as np
import pytest

from insightface_detector.io import load_image


def _encode_png():
    ok, buffer = cv2.imencode(".png", np.zeros((4, 4, 3), dtype=np.uint8))
    assert ok
    return buffer.tobytes()


def test_load_image_reads_unicode_path(tmp_path):
    path = tmp_path / "caf\u00e9_\u00f1.png"
    path.write_bytes(_encode_png())

    image = load_image(path)
    assert image.shape[:2] == (4, 4)


def test_load_image_rejects_non_image(tmp_path):
    path = tmp_path / "bad.jpg"
    path.write_bytes(b"not an image")

    with pytest.raises(ValueError):
        load_image(path)


def test_load_image_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.png"
    path.write_bytes(b"")

    with pytest.raises(ValueError):
        load_image(path)
