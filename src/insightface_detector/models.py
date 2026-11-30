from __future__ import annotations

from typing import TypedDict


class Face(TypedDict, total=False):
    """One detected face as serialized to JSON.

    ``total=False`` because ``similarity`` is only present after
    ``filter_by_similarity`` and ``age``/``gender`` depend on the loaded models.
    """

    bbox: list[int]
    landmarks: list[list[float]]
    score: float
    age: int | None
    gender: int | None
    embedding: list[float] | None
    similarity: float
