from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "Collection",
    "EaseRecommender",
    "RecommendedPage",
    "RecommendedRow",
    "TwoTowerRecommender",
    "recommend",
]

class RecommendedRow:
    def __init__(self, collection_index: int, items: Sequence[int]) -> None: ...
    @property
    def collection_index(self) -> int: ...
    @property
    def items(self) -> tuple[int, ...]: ...
    def to_dict(self) -> dict[str, Any]: ...

class RecommendedPage:
    def __init__(self, rows: Sequence[RecommendedRow], score: float) -> None: ...
    @property
    def rows(self) -> tuple[RecommendedRow, ...]: ...
    @property
    def score(self) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...

class Collection:
    def __init__(
        self, scores: Sequence[float], items: Sequence[int], is_sorted: bool = False
    ) -> None: ...
    @property
    def scores(self) -> tuple[float, ...]: ...
    @property
    def items(self) -> tuple[int, ...]: ...
    @property
    def is_sorted(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...

class EaseRecommender:
    def __init__(
        self,
        ease_mat: np.ndarray | list[list[float]],
        items_in_collections: list[list[int]],
        position_mask: list[float],
        *,
        num_rows: int,
        temp_penalty: float,
        cooling_factor: float,
        item_affinities: list[list[float]] | None = None,
        collection_scores: list[float] | None = None,
    ) -> None: ...
    def recommend(self, history: list[int]) -> RecommendedPage: ...

class TwoTowerRecommender:
    def __init__(
        self,
        embeddings: np.ndarray | list[list[float]],
        items_in_collections: list[list[int]],
        position_mask: list[float],
        *,
        num_rows: int,
        temp_penalty: float,
        cooling_factor: float,
        item_affinities: list[list[float]] | None = None,
        collection_scores: list[float] | None = None,
    ) -> None: ...
    def recommend(self, user_embedding: list[float]) -> RecommendedPage: ...

def recommend(
    collections: list[Collection],
    position_mask: list[float],
    num_rows: int,
    *,
    temp_penalty: float = 10.0,
    cooling_factor: float = 0.85,
    beam_width: int = 1,
) -> RecommendedPage: ...
