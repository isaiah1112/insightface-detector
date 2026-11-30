import os

import click
import cv2
import numpy as np
from click.testing import CliRunner

from insightface_detector.cli import _unique_base_names, collect_images, main


def _write_image(path):
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), img)


def test_cli_uses_click_command():
    assert isinstance(main, click.core.Command)

    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "Usage:" in result.output


def test_cli_reports_version():
    result = CliRunner().invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "insightface-detect" in result.output
    assert "0.1.0" in result.output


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


def test_unique_base_names_disambiguates_duplicates(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    p1 = tmp_path / "a" / "face.jpg"
    p2 = tmp_path / "b" / "face.jpg"
    p1.write_bytes(b"x")
    p2.write_bytes(b"x")

    names = _unique_base_names([str(p1), str(p2)])
    assert names[str(p1)] != names[str(p2)]


def test_cli_accepts_multiple_images(monkeypatch, tmp_path):
    img1 = tmp_path / "one.jpg"
    img2 = tmp_path / "two.jpg"
    _write_image(img1)
    _write_image(img2)

    class FakeDetector:
        def __init__(self, *args, **kwargs):
            pass

        def get_embedding(self, path):
            return None

        def detect_image(self, image):
            return []

    monkeypatch.setattr("insightface_detector.cli.InsightFaceDetector", FakeDetector)

    result = CliRunner().invoke(main, [str(img1), str(img2)])

    assert result.exit_code == 0
    assert str(img1) in result.output
    assert str(img2) in result.output
