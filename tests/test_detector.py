import numpy as np
import pytest

from insightface_detector import detector as det
from insightface_detector.detector import InsightFaceDetector


class FakeFace:
    def __init__(self, bbox, score=0.9, embedding=None, kps=None, age=None, gender=None):
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.det_score = score
        self.embedding = embedding
        self.kps = kps
        self.age = age
        self.gender = gender


def test_resolve_providers_defaults_to_coreml_when_available(monkeypatch):
    monkeypatch.setattr(
        det, "_available_providers", lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    )
    assert det.resolve_providers(None) == ["CoreMLExecutionProvider", "CPUExecutionProvider"]


def test_resolve_providers_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(det, "_available_providers", lambda: ["CPUExecutionProvider"])
    assert det.resolve_providers(None) == ["CPUExecutionProvider"]


def test_resolve_providers_respects_explicit():
    assert det.resolve_providers(["CPUExecutionProvider"]) == ["CPUExecutionProvider"]


def test_resolve_ctx_id_auto():
    assert det.resolve_ctx_id(["CPUExecutionProvider"]) == -1
    assert det.resolve_ctx_id(["CoreMLExecutionProvider", "CPUExecutionProvider"]) == 0
    assert det.resolve_ctx_id(["CoreMLExecutionProvider"], ctx_id=2) == 2


def test_resolve_allowed_modules():
    assert det.resolve_allowed_modules() == ["detection", "recognition"]
    assert det.resolve_allowed_modules(include_genderage=True) == [
        "detection",
        "recognition",
        "genderage",
    ]


def test_to_results_uses_kps_for_landmarks():
    kps = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
    face = FakeFace([1, 2, 30, 40], score=0.75, embedding=np.array([1.0, 0.0]), kps=kps)

    [result] = InsightFaceDetector._to_results([face])

    assert result["landmarks"] == kps
    assert result["bbox"] == [1, 2, 30, 40]
    assert result["score"] == pytest.approx(0.75)
    assert result["age"] is None
    assert result["gender"] is None
    assert result["embedding"] == [1.0, 0.0]


def test_select_face_defaults_to_largest():
    small = FakeFace([0, 0, 10, 10])
    large = FakeFace([0, 0, 50, 50])
    assert InsightFaceDetector._select_face([small, large]) is large


def test_select_face_by_index():
    first = FakeFace([0, 0, 10, 10])
    second = FakeFace([0, 0, 50, 50])
    assert InsightFaceDetector._select_face([first, second], face_index=0) is first


def test_select_face_index_out_of_range():
    with pytest.raises(ValueError):
        InsightFaceDetector._select_face([FakeFace([0, 0, 10, 10])], face_index=3)


def test_init_wires_options(monkeypatch):
    captured = {}

    class FakeApp:
        def __init__(self, name, providers, allowed_modules):
            captured["name"] = name
            captured["providers"] = providers
            captured["allowed_modules"] = allowed_modules

        def prepare(self, ctx_id, det_size, det_thresh):
            captured["ctx_id"] = ctx_id
            captured["det_size"] = det_size
            captured["det_thresh"] = det_thresh

    monkeypatch.setattr(det, "FaceAnalysis", FakeApp)
    monkeypatch.setattr(det, "_available_providers", lambda: ["CPUExecutionProvider"])

    InsightFaceDetector(
        model_name="buffalo_s",
        det_size=(320, 320),
        det_thresh=0.6,
        include_genderage=True,
    )

    assert captured["name"] == "buffalo_s"
    assert captured["providers"] == ["CPUExecutionProvider"]
    assert captured["ctx_id"] == -1
    assert captured["allowed_modules"] == ["detection", "recognition", "genderage"]
    assert captured["det_size"] == (320, 320)
    assert captured["det_thresh"] == 0.6
