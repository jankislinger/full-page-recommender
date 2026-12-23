"""Benchmark `recommend` on a synthetic full-page recommendation problem.

Generates 2,000 random collections of 250 items each (from a catalog of 20,000
items), recommends a page of 250 rows with 48 items per row, and prints the page
followed by the elapsed time. Only the `recommend` call is timed; generating the
input data is excluded.

Run from the repository root:

    maturin develop --release
    uv run scripts/benchmark_recommend.py

Note:
    Build with `maturin develop --release` to get the fast recommendations. Plain
    `maturin develop` creates an unoptimized debug build, which is not suitable
    for benchmarking.

Results:
    Elapsed: 6.5 ms (median of 100 runs, range 6.0-11.4 ms), release build.

    Measured on 2026-12-23 with:
        - CPU: Apple M4 Pro (12 cores)
        - Memory: 48 GB
        - OS: macOS 27.3
        - Python 3.15.3, Rust 1.100.1
"""

import random
import time

from full_page_recommender import Collection, recommend

NUM_COLLECTIONS = 2_000
NUM_ITEMS_IN_COLLECTION = 250
NUM_ITEMS = 20_000
NUM_ROWS = 250
NUM_ITEMS_ROW = 48
SORTED_RATIO = 0.05
POSITION_DECAY = 0.8
# Items heat up by their position weight, which is 0.2 for the first position, so
# this divides the score of an item just shown first by 100_000 ** 0.2 = 10.
TEMP_PENALTY = 100_000
RANDOM_SEED = 42


def main() -> None:
    """Run a synthetic recommendation benchmark and print results."""
    random.seed(RANDOM_SEED)

    position_mask = [POSITION_DECAY**i for i in range(NUM_ITEMS_ROW)]
    position_mask = [x / sum(position_mask) for x in position_mask]

    collections = [
        Collection(
            scores=[random.random() for _ in range(NUM_ITEMS_IN_COLLECTION)],
            items=[random.randrange(NUM_ITEMS) for _ in range(NUM_ITEMS_IN_COLLECTION)],
            is_sorted=random.random() < SORTED_RATIO,
        )
        for _ in range(NUM_COLLECTIONS)
    ]

    start_time = time.time()
    page = recommend(
        collections,
        position_mask,
        num_rows=NUM_ROWS,
        temp_penalty=TEMP_PENALTY,
    )
    elapsed = time.time() - start_time

    for i, row in enumerate(page.rows):
        print(f"Row {i + 1}: Collection {row.collection_index}")
        print(f"Items: {row.items}")

    print(f"\nScore: {page.score:.4f}")
    print(f"Elapsed: {elapsed * 1000:.1f}ms")


if __name__ == "__main__":
    main()
