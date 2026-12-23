import numpy as np

from .models import RecommendedPage

__all__ = ["PyCollection", "PyEaseFPR", "PyTwoTowerFPR", "recommend"]

class PyCollection:
    def __init__(
        self, scores: list[float], items: list[int], is_sorted: bool = False
    ) -> None: ...

class PyEaseFPR:
    def __init__(
        self,
        ease_mat: np.ndarray | list[list[float]],
        items_in_collections: list[list[int]],
        position_mask: list[float],
        *,
        num_rows: int,
        temp_penalty: float,
        cooling_factor: float,
    ) -> None: ...
    def recommend(self, history: list[int]) -> RecommendedPage: ...

class PyTwoTowerFPR:
    def __init__(
        self,
        embeddings: np.ndarray | list[list[float]],
        items_in_collections: list[list[int]],
        position_mask: list[float],
        *,
        num_rows: int,
        temp_penalty: float,
        cooling_factor: float,
    ) -> None: ...
    def recommend(self, user_embedding: list[float]) -> RecommendedPage: ...

def recommend(
    collections: list[PyCollection],
    position_mask: list[float],
    num_rows: int,
    *,
    temp_penalty: float = 0.1,
    cooling_factor: float = 0.85,
    beam_width: int = 1,
) -> RecommendedPage: ...
