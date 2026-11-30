from __future__ import annotations

import numpy as np
from insightface.app import FaceAnalysis

from .io import load_image
from .models import Face

DEFAULT_MODEL = "buffalo_l"
BASE_MODULES = ("detection", "recognition")


def _available_providers():
    import onnxruntime as ort

    return list(ort.get_available_providers())


def resolve_providers(providers=None):
    """Return the ONNX Runtime provider list, preferring CoreML when present."""
    if providers:
        return list(providers)

    available = _available_providers()
    if "CoreMLExecutionProvider" in available:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def resolve_ctx_id(providers, ctx_id=None):
    """Pick the device id. InsightFace forces CPU when ctx_id is negative."""
    if ctx_id is not None:
        return ctx_id
    return -1 if providers and providers[0] == "CPUExecutionProvider" else 0


def resolve_allowed_modules(include_genderage=False, allowed_modules=None):
    if allowed_modules is not None:
        return list(allowed_modules)

    modules = list(BASE_MODULES)
    if include_genderage:
        modules.append("genderage")
    return modules


def cosine_similarity(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)


class InsightFaceDetector:
    def __init__(
        self,
        model_name=DEFAULT_MODEL,
        det_size=(640, 640),
        det_thresh=0.5,
        providers=None,
        ctx_id=None,
        allowed_modules=None,
        include_genderage=False,
    ):
        self.model_name = model_name
        self.providers = resolve_providers(providers)
        self.ctx_id = resolve_ctx_id(self.providers, ctx_id)
        self.allowed_modules = resolve_allowed_modules(include_genderage, allowed_modules)

        self.app = FaceAnalysis(
            name=model_name,
            providers=self.providers,
            allowed_modules=self.allowed_modules,
        )
        self.app.prepare(ctx_id=self.ctx_id, det_size=det_size, det_thresh=det_thresh)

    @staticmethod
    def _landmarks(face):
        kps = getattr(face, "kps", None)
        if kps is not None:
            return np.asarray(kps).tolist()
        landmark = getattr(face, "landmark_2d_106", None)
        if landmark is not None:
            return np.asarray(landmark).tolist()
        return []

    @staticmethod
    def _to_results(faces) -> list[Face]:
        results: list[Face] = []
        for face in faces:
            bbox = np.asarray(face.bbox).astype(int).tolist()
            embedding = face.embedding.tolist() if face.embedding is not None else None

            results.append(
                {
                    "bbox": bbox,
                    "landmarks": InsightFaceDetector._landmarks(face),
                    "score": float(face.det_score),
                    "age": int(face.age) if face.age is not None else None,
                    "gender": int(face.gender) if face.gender is not None else None,
                    "embedding": embedding,
                }
            )
        return results

    def detect_image(self, image) -> list[Face]:
        """Detect faces in an in-memory BGR image array."""
        return self._to_results(self.app.get(image))

    def detect(self, image_path) -> list[Face]:
        return self.detect_image(load_image(image_path))

    @staticmethod
    def _select_face(faces, face_index=None):
        if face_index is not None:
            if face_index < 0 or face_index >= len(faces):
                raise ValueError(
                    f"Target face index {face_index} is out of range for "
                    f"{len(faces)} detected face(s)."
                )
            return faces[face_index]

        def area(face):
            x1, y1, x2, y2 = face.bbox
            return (x2 - x1) * (y2 - y1)

        return max(faces, key=area)

    def get_embedding(self, image_path, face_index=None):
        """Extract an embedding from a target image.

        By default the largest detected face is used; ``face_index`` selects a
        specific detection instead.
        """
        img = load_image(image_path)

        faces = self.app.get(img)
        if not faces:
            raise ValueError(
                "Target face could not be detected. "
                "Use a less-cropped image or increase padding when saving the target face."
            )

        face = self._select_face(faces, face_index)
        if face.embedding is None:
            raise ValueError("Target face has no embedding.")

        return face.embedding.tolist()

    def filter_by_similarity(self, faces, target_embedding, threshold) -> list[Face]:
        """Return new face records whose embedding matches the target.

        Similarities are computed in one matrix operation, and input records are
        never mutated: each match is a copy carrying ``similarity``.
        """
        candidates = [face for face in faces if face.get("embedding") is not None]
        if not candidates:
            return []

        matrix = np.asarray([face["embedding"] for face in candidates], dtype=np.float64)
        target = np.asarray(target_embedding, dtype=np.float64)

        target_norm = float(np.linalg.norm(target))
        if target_norm == 0:
            return []

        norms = np.linalg.norm(matrix, axis=1)
        valid = norms != 0
        if not valid.any():
            return []

        comparable = [face for face, keep in zip(candidates, valid, strict=True) if keep]
        similarities = (matrix[valid] @ target) / (norms[valid] * target_norm)

        matched: list[Face] = []
        for face, similarity in zip(comparable, similarities, strict=True):
            value = float(similarity)
            if value >= threshold:
                matched.append({**face, "similarity": value})
        return matched
