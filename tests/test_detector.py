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


def _detector_with_faces(faces):
    detector = InsightFaceDetector.__new__(InsightFaceDetector)
    detector.app = type("App", (), {"get": lambda self, image: faces})()
    return detector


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


def test_cosine_similarity_edge_cases():
    assert det.cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert det.cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert det.cosine_similarity([0, 0], [1, 0]) == 0.0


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


def test_detect_image_serializes_faces():
    detector = _detector_with_faces([FakeFace([0, 0, 5, 5], embedding=np.array([1.0, 0.0]))])

    [result] = detector.detect_image(np.zeros((8, 8, 3), dtype=np.uint8))

    assert result["bbox"] == [0, 0, 5, 5]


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


def test_filter_by_similarity_threshold_and_non_mutating():
    faces = [
        {"bbox": [0, 0, 1, 1], "score": 0.9, "embedding": [1.0, 0.0]},
        {"bbox": [0, 0, 1, 1], "score": 0.8, "embedding": [0.0, 1.0]},
    ]
    detector = InsightFaceDetector.__new__(InsightFaceDetector)

    matched = detector.filter_by_similarity(faces, [1.0, 0.0], threshold=0.9)

    assert len(matched) == 1
    assert matched[0]["similarity"] == pytest.approx(1.0)
    assert "similarity" not in faces[0]


def test_filter_by_similarity_skips_missing_and_zero_embeddings():
    faces = [
        {"bbox": [0, 0, 1, 1], "score": 0.9, "embedding": None},
        {"bbox": [0, 0, 1, 1], "score": 0.9, "embedding": [0.0, 0.0]},
    ]
    detector = InsightFaceDetector.__new__(InsightFaceDetector)

    assert detector.filter_by_similarity(faces, [1.0, 0.0], threshold=0.0) == []


def test_get_embedding_raises_when_no_face(monkeypatch):
    detector = _detector_with_faces([])
    monkeypatch.setattr(det, "load_image", lambda path: np.zeros((4, 4, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="could not be detected"):
        detector.get_embedding("unused.jpg")


def test_get_embedding_returns_largest_face_embedding(monkeypatch):
    small = FakeFace([0, 0, 2, 2], embedding=np.array([0.0, 1.0]))
    large = FakeFace([0, 0, 9, 9], embedding=np.array([1.0, 0.0]))
    detector = _detector_with_faces([small, large])
    monkeypatch.setattr(det, "load_image", lambda path: np.zeros((10, 10, 3), dtype=np.uint8))

    assert detector.get_embedding("unused.jpg") == [1.0, 0.0]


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
