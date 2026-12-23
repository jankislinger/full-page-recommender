"""Compare speed and page score of `recommend` for multiple beam widths.

Generates the same synthetic problem as `benchmark_recommend.py` and recommends
a page with each beam width. Prints the median time of the `recommend` call and
the final score of the page.

Run from the repository root:

    maturin develop --release
    uv run scripts/benchmark_beam_width.py

Note:
    Build with `maturin develop --release`. Plain `maturin develop` creates an
    unoptimized debug build, which is not suitable for benchmarking.

    All CPU cores are used by default. Set the `RAYON_NUM_THREADS` environment
    variable to limit the number of threads.
"""

import random
import statistics
import time

from full_page_recommender import PyCollection, recommend

BEAM_WIDTHS = [1, 2, 4, 8, 16, 32]
NUM_REPEATS = 3
NUM_COLLECTIONS = 2_000
NUM_ITEMS_IN_COLLECTION = 250
NUM_ITEMS = 20_000
NUM_ROWS = 250
NUM_ITEMS_ROW = 48
SORTED_RATIO = 0.05
POSITION_DECAY = 0.8
RANDOM_SEED = 42


def main() -> None:
    """Run the benchmark for each beam width and print results."""
    random.seed(RANDOM_SEED)

    position_mask = [POSITION_DECAY**i for i in range(NUM_ITEMS_ROW)]
    position_mask = [x / sum(position_mask) for x in position_mask]

    collections = [
        PyCollection(
            scores=[random.random() for _ in range(NUM_ITEMS_IN_COLLECTION)],
            items=[random.randrange(NUM_ITEMS) for _ in range(NUM_ITEMS_IN_COLLECTION)],
            is_sorted=random.random() < SORTED_RATIO,
        )
        for _ in range(NUM_COLLECTIONS)
    ]

    print(f"{'Width':>5}  {'Time [ms]':>10}  {'Score':>10}  {'vs. first':>10}")
    baseline = None
    for beam_width in BEAM_WIDTHS:
        times = []
        score = 0.0
        for _ in range(NUM_REPEATS):
            start_time = time.perf_counter()
            page = recommend(
                collections, position_mask, num_rows=NUM_ROWS, beam_width=beam_width
            )
            times.append(time.perf_counter() - start_time)
            score = page.score
        if baseline is None:
            baseline = score

        elapsed_ms = statistics.median(times) * 1000
        change = score / baseline - 1
        print(f"{beam_width:>5}  {elapsed_ms:>10.1f}  {score:>10.6f}  {change:>+10.4%}")


if __name__ == "__main__":
    main()
