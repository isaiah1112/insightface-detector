import os

import cv2
import numpy as np
import pytest

from insightface_detector.visualize import save_face_images


def _image(height=100, width=100):
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_save_face_images_padding_is_clamped(tmp_path):
    faces = [{"bbox": [2, 3, 40, 50], "score": 0.9}]
    written = save_face_images(_image(), faces, str(tmp_path), padding=1000)

    assert len(written) == 1
    crop = cv2.imread(written[0])
    assert crop.shape[:2] == (100, 100)


def test_save_face_images_raises_on_failed_write(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, "imwrite", lambda *args, **kwargs: False)
    faces = [{"bbox": [0, 0, 10, 10], "score": 0.5}]

    with pytest.raises(RuntimeError):
        save_face_images(_image(), faces, str(tmp_path))


def test_save_face_images_refuses_to_overwrite(tmp_path):
    faces = [{"bbox": [0, 0, 10, 10], "score": 0.5}]
    save_face_images(_image(), faces, str(tmp_path), base_name="dup")

    with pytest.raises(FileExistsError):
        save_face_images(_image(), faces, str(tmp_path), base_name="dup", overwrite=False)


def test_save_face_images_accepts_path_input(tmp_path):
    img_path = tmp_path / "source.png"
    cv2.imwrite(str(img_path), _image(20, 20))
    faces = [{"bbox": [0, 0, 10, 10], "score": 0.5}]

    written = save_face_images(str(img_path), faces, str(tmp_path))

    assert len(written) == 1
    assert os.path.basename(written[0]).startswith("source_face_0_")


def test_save_face_images_includes_similarity_when_present(tmp_path):
    faces = [{"bbox": [0, 0, 10, 10], "score": 0.5, "similarity": 0.75}]

    written = save_face_images(_image(), faces, str(tmp_path), base_name="sim")

    assert "sim-0.750" in os.path.basename(written[0])


def test_save_face_images_rejects_invalid_format(tmp_path):
    with pytest.raises(ValueError):
        save_face_images(_image(), [], str(tmp_path), image_format="gif")
