"""Pydantic models for full-page recommender outputs."""

from pydantic import BaseModel, ConfigDict


class RecommendedRow(BaseModel):
    """A single recommended row on a full page.

    Used as the element type of
    [`RecommendedPage.rows`][full_page_recommender.models.RecommendedPage]
    to represent each selected collection and its ordered items.

    Attributes:
        collection_index (int): Index of the recommended collection.
        items (list[int]): Ordered indices of the recommended items in the row.
    """

    model_config = ConfigDict(frozen=True)

    collection_index: int
    items: list[int]


class RecommendedPage(BaseModel):
    """A full-page recommendation consisting of ordered rows.

    Returned by [`recommend`][full_page_recommender.recommend],
    [`PyEaseFPR.recommend`][full_page_recommender.PyEaseFPR.recommend], and
    [`PyTwoTowerFPR.recommend`][full_page_recommender.PyTwoTowerFPR.recommend].

    Attributes:
        rows (list[RecommendedRow]): Ordered recommended rows on the page.
        score (float): Discounted sum of the recommended row scores.
    """

    model_config = ConfigDict(frozen=True)

    rows: list[RecommendedRow]
    score: float

    def __repr__(self) -> str:
        """Return a multi-line Python-formatted representation of the page."""
        if not self.rows:
            return f"RecommendedPage(rows=[], score={self.score!r})"
        formatted_rows = ",\n".join(f"        {row!r}" for row in self.rows)
        return (
            f"RecommendedPage(\n"
            f"    rows=[\n{formatted_rows},\n    ],\n"
            f"    score={self.score!r},\n"
            f")"
        )

    def __str__(self) -> str:
        """Return a multi-line formatted string representation of the page."""
        return repr(self)
