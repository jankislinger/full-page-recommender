"""Polars DataFrame helpers for full-page recommendations."""

from typing import Any

import polars as pl

from full_page_recommender import Collection, recommend


def recommend_frames_2(
    items: pl.DataFrame,
    collections: pl.DataFrame,
    items_in_collections: pl.DataFrame,
    *,
    position_mask: list[float],
    num_rows: int,
    **kwargs: Any,
) -> pl.DataFrame:
    """Run recommender from a data frame.

    Args:
        items (pl.DataFrame): A data frame containing items.
        collections (pl.DataFrame): A data frame containing collections.
        items_in_collections (pl.DataFrame): A data frame containing items
            in collections.
        position_mask (list[float]): Weights of column position.
        num_rows (int): Number of rows to recommend.
        **kwargs: Additional keyword arguments passed to `recommend`.

    Returns:
        pl.DataFrame: A data frame containing recommendations.

    Examples:
        >>> items_ = pl.DataFrame({
        ...     "item_id": [0, 1, 2, 3, 4],
        ...     "item_score": [0.5, 0.1, 0.3, 0.3, 0.2],
        ... })
        >>> collections_ = pl.DataFrame({
        ...     "collection_id": [0, 1],
        ...     "is_sorted": [False, True],
        ...     "collection_score": [1.0, 0.3]
        ... })
        >>> items_in_collections_ = pl.DataFrame({
        ...     "item_id": [1, 4, 0, 1, 2, 3],
        ...     "collection_id": [0, 0, 1, 1, 1, 1],
        ...     "affinity": [0.5, 0.1, 0.3, 0.3, 0.2, 0.1],
        ... })
        >>> recommend_frames_2(
        ...     items_, collections_, items_in_collections_,
        ...     position_mask=[0.6, 0.3, 0.1], num_rows=1,
        ... )
        shape: (2, 4)
        ┌─────────┬────────────┬───────────────┬─────────┐
        │ row_idx ┆ column_idx ┆ collection_id ┆ item_id │
        │ ---     ┆ ---        ┆ ---           ┆ ---     │
        │ i64     ┆ i64        ┆ i64           ┆ i64     │
        ╞═════════╪════════════╪═══════════════╪═════════╡
        │ 0       ┆ 0          ┆ 0             ┆ 1       │
        │ 0       ┆ 1          ┆ 0             ┆ 4       │
        └─────────┴────────────┴───────────────┴─────────┘

    """
    items = items.select("item_id", "item_score")
    collections = collections.select("collection_id", "is_sorted", "collection_score")
    items_in_collections = items_in_collections.select(
        "item_id", "collection_id", "affinity"
    )
    collections = (
        items.join(items_in_collections, on="item_id")
        .join(collections, on="collection_id")
        .with_columns(score=score_fun())
        .group_by("collection_id", "is_sorted")
        .agg(
            pl.col("item_id").alias("item_ids"),
            pl.col("score").alias("scores"),
        )
        .sort("collection_id")
        .with_columns(collection_index=pl.int_range(pl.len()))
    )
    py_collections = into_collection_list(collections)
    recommendations = recommend(py_collections, position_mask, num_rows, **kwargs)
    return (
        pl.DataFrame(
            [(r.collection_index, list(r.items)) for r in recommendations.rows],
            schema=["collection_index", "item_ids"],
            orient="row",
        )
        .with_columns(pl.int_range(pl.len()).alias("row_idx"))
        .join(
            collections.select("collection_id", "collection_index"),
            on="collection_index",
        )
        .drop("collection_index")
        .explode("item_ids")
        .rename({"item_ids": "item_id"})
        .with_columns(pl.int_range(pl.len()).over("row_idx").alias("column_idx"))
        .select("row_idx", "column_idx", "collection_id", "item_id")
        .sort("row_idx", "column_idx")
    )


def score_fun() -> pl.Expr:
    """Return the Polars expression used to compute item-collection scores."""
    return pl.col("item_score") * pl.col("collection_score") * pl.col("affinity")


def recommend_frame(
    collections: pl.DataFrame, items_in_collections: pl.DataFrame
) -> pl.DataFrame:
    """Run recommender from a data frame.

    Args:
        collections (pl.DataFrame): A data frame containing collections.
        items_in_collections (pl.DataFrame): A data frame containing items
            in collections.

    Returns:
        pl.DataFrame: A data frame containing recommendations.

    Examples:
        >>> collections_ = pl.DataFrame({
        ...     "index": [0, 1],
        ...     "is_sorted": [False, True],
        ... })
        >>> items_in_collections_ = pl.DataFrame({
        ...     "collection": [0, 0, 1, 1, 1, 1],
        ...     "item": [1, 4, 0, 1, 2, 3],
        ...     "score": [0.5, 0.1, 0.3, 0.3, 0.2, 0.1],
        ... })
        >>> recommend_frame(collections_, items_in_collections_)
        shape: (2, 4)
        ┌────────────┬───────┬─────────────────────┬───────────────┐
        │ collection ┆ items ┆ collection_position ┆ item_position │
        │ ---        ┆ ---   ┆ ---                 ┆ ---           │
        │ i64        ┆ i64   ┆ i64                 ┆ i64           │
        ╞════════════╪═══════╪═════════════════════╪═══════════════╡
        │ 0          ┆ 1     ┆ 0                   ┆ 0             │
        │ 0          ┆ 4     ┆ 0                   ┆ 1             │
        └────────────┴───────┴─────────────────────┴───────────────┘

    """
    collections = (
        items_in_collections.group_by("collection")
        .agg(pl.col("item"), pl.col("score"))
        .join(collections, left_on="collection", right_on="index")
        .sort("collection")
    )
    py_collections = [
        Collection(row["score"], row["item"], row["is_sorted"])
        for row in collections.iter_rows(named=True)
    ]
    recommendations = recommend(py_collections, [0.8, 0.2], 1)
    return (
        pl.DataFrame(
            [(r.collection_index, list(r.items)) for r in recommendations.rows],
            schema=["collection", "items"],
            orient="row",
        )
        .with_columns(pl.int_range(pl.len()).alias("collection_position"))
        .explode("items")
        .with_columns(pl.int_range(pl.len()).over("collection").alias("item_position"))
    )


def into_collection_list(collections: pl.DataFrame) -> list[Collection]:
    """Convert a grouped collections DataFrame into a list of Collection objects."""
    collections = collections.select("scores", "item_ids", "is_sorted")
    return [Collection(*row) for row in collections.iter_rows()]
