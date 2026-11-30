import json
import os
from importlib.metadata import version

import click
import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from insightface_detector.cli import _unique_base_names, collect_images, main


def _write_image(path):
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), img)


def _all_output(result):
    return (result.output or "") + (getattr(result, "stderr", "") or "")


def test_cli_uses_click_command():
    assert isinstance(main, click.core.Command)

    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "Usage:" in result.output


def test_cli_reports_version():
    result = CliRunner().invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "insightface-detect" in result.output
    assert version("insightface-detector") in result.output


def test_collect_images_supports_directory_and_multiple_paths(tmp_path):
    img1 = tmp_path / "one.jpg"
    img2 = tmp_path / "two.png"
    img1.write_bytes(b"fake")
    img2.write_bytes(b"fake")

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    img3 = image_dir / "three.jpg"
    img3.write_bytes(b"fake")

    result = collect_images([str(img1), str(image_dir), str(img2)])
    assert result == sorted([str(img1), str(img2), str(img3)])


def test_collect_images_is_case_insensitive(tmp_path):
    image_dir = tmp_path / "imgs"
    image_dir.mkdir()
    for name in ("A.JPG", "b.PnG", "c.Jpeg", "notes.txt"):
        (image_dir / name).write_bytes(b"x")

    result = collect_images([str(image_dir)])
    assert {os.path.basename(p) for p in result} == {"A.JPG", "b.PnG", "c.Jpeg"}


def test_collect_images_recursive(tmp_path):
    image_dir = tmp_path / "imgs"
    nested = image_dir / "sub"
    nested.mkdir(parents=True)
    top = image_dir / "top.jpg"
    deep = nested / "deep.PNG"
    top.write_bytes(b"x")
    deep.write_bytes(b"x")

    assert collect_images([str(image_dir)]) == [str(top)]
    assert collect_images([str(image_dir)], recursive=True) == sorted([str(top), str(deep)])


def test_collect_images_expands_glob(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.png").write_bytes(b"x")

    assert collect_images([str(tmp_path / "*.jpg")]) == [str(tmp_path / "a.jpg")]


def test_collect_images_deduplicates(tmp_path):
    img = tmp_path / "a.jpg"
    img.write_bytes(b"x")

    assert collect_images([str(img), str(img)]) == [str(img)]


def test_collect_images_rejects_missing_path(tmp_path):
    with pytest.raises(ValueError):
        collect_images([str(tmp_path / "nope")])


def test_unique_base_names_disambiguates_duplicates(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    p1 = tmp_path / "a" / "face.jpg"
    p2 = tmp_path / "b" / "face.jpg"
    p1.write_bytes(b"x")
    p2.write_bytes(b"x")

    names = _unique_base_names([str(p1), str(p2)])
    assert names[str(p1)] != names[str(p2)]


class EmptyDetector:
    def __init__(self, *args, **kwargs):
        pass

    def get_embedding(self, path, face_index=None):
        return None

    def detect_image(self, image):
        return []


def _face(score, embedding):
    return {
        "bbox": [0, 0, 10, 10],
        "landmarks": [],
        "score": score,
        "age": None,
        "gender": None,
        "embedding": embedding,
    }


class FacesDetector:
    def __init__(self, *args, **kwargs):
        pass

    def get_embedding(self, path, face_index=None):
        return None

    def detect_image(self, image):
        return [_face(0.9, [0.1, 0.2]), _face(0.8, [0.3, 0.4])]


def test_cli_accepts_multiple_images(monkeypatch, tmp_path):
    img1 = tmp_path / "one.jpg"
    img2 = tmp_path / "two.jpg"
    _write_image(img1)
    _write_image(img2)

    monkeypatch.setattr("insightface_detector.cli.InsightFaceDetector", EmptyDetector)

    result = CliRunner().invoke(main, [str(img1), str(img2)])

    assert result.exit_code == 0
    assert str(img1) in result.output
    assert str(img2) in result.output


def test_default_keeps_all_faces_and_omits_embeddings(monkeypatch, tmp_path):
    img = tmp_path / "one.jpg"
    _write_image(img)
    monkeypatch.setattr("insightface_detector.cli.InsightFaceDetector", FacesDetector)

    result = CliRunner().invoke(main, [str(img)])

    assert result.exit_code == 0
    faces = json.loads(result.output)[str(img)]
    assert len(faces) == 2
    assert "embedding" not in faces[0]


def test_embeddings_flag_includes_embeddings(monkeypatch, tmp_path):
    img = tmp_path / "one.jpg"
    _write_image(img)
    monkeypatch.setattr("insightface_detector.cli.InsightFaceDetector", FacesDetector)

    result = CliRunner().invoke(main, [str(img), "--embeddings"])

    assert result.exit_code == 0
    faces = json.loads(result.output)[str(img)]
    assert faces[0]["embedding"] == [0.1, 0.2]


def test_max_faces_limits_results(monkeypatch, tmp_path):
    img = tmp_path / "one.jpg"
    _write_image(img)
    monkeypatch.setattr("insightface_detector.cli.InsightFaceDetector", FacesDetector)

    result = CliRunner().invoke(main, [str(img), "--max-faces", "1"])

    assert result.exit_code == 0
    assert len(json.loads(result.output)[str(img)]) == 1


def test_sort_by_similarity_requires_target_face(monkeypatch, tmp_path):
    img = tmp_path / "one.jpg"
    _write_image(img)
    monkeypatch.setattr("insightface_detector.cli.InsightFaceDetector", FacesDetector)

    result = CliRunner().invoke(main, [str(img), "--sort-by", "similarity"])

    assert result.exit_code != 0
    assert "--sort-by similarity requires --target-face" in _all_output(result)


def test_detection_error_is_reported_without_traceback(monkeypatch, tmp_path):
    img = tmp_path / "one.jpg"
    _write_image(img)

    class BoomDetector(FacesDetector):
        def detect_image(self, image):
            raise ValueError("boom")

    monkeypatch.setattr("insightface_detector.cli.InsightFaceDetector", BoomDetector)

    result = CliRunner().invoke(main, [str(img)])

    assert result.exit_code != 0
    assert "boom" in _all_output(result)
    assert "Traceback" not in _all_output(result)


def test_workers_do_not_change_results(monkeypatch, tmp_path):
    img1 = tmp_path / "one.jpg"
    img2 = tmp_path / "two.jpg"
    _write_image(img1)
    _write_image(img2)
    monkeypatch.setattr("insightface_detector.cli.InsightFaceDetector", FacesDetector)

    sequential = CliRunner().invoke(main, [str(img1), str(img2), "--workers", "1"])
    parallel = CliRunner().invoke(main, [str(img1), str(img2), "--workers", "4"])

    assert sequential.exit_code == 0
    assert parallel.exit_code == 0
    assert json.loads(sequential.output) == json.loads(parallel.output)
