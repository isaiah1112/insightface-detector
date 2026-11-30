import base64

import cv2
import numpy as np
import pytest

from insightface_detector.io import load_image

# A 20x10 JPEG tagged EXIF orientation=6 (rotate 90 CW). After orientation is
# applied the decoded image is 10x20, so shape[:2] == (20, 10).
_EXIF_ROTATED_JPEG = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAKABQDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD5/ooooAKKKKAP/9k="
)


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


def test_load_image_applies_exif_orientation(tmp_path):
    path = tmp_path / "rotated.jpg"
    path.write_bytes(base64.b64decode(_EXIF_ROTATED_JPEG))

    image = load_image(path)
    assert image.shape[:2] == (20, 10)
