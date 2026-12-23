"""Unit tests for full_page_recommender."""

import random
import time
import unittest

import numpy as np
from full_page_recommender import (
    PyCollection,
    PyEaseFPR,
    PyTwoTowerFPR,
    RecommendedPage,
    RecommendedRow,
    recommend,
)


class TestPyCollection(unittest.TestCase):
    """Tests for PyCollection."""

    def test_py_collections_init(self):
        """Test PyCollection initialization."""
        PyCollection(scores=[0.5, 0.1], items=[1, 4], is_sorted=False)


class TestRecommend(unittest.TestCase):
    """Tests for the recommend function."""

    def test_recommend(self):
        """Test basic recommendation generation."""
        collections = [
            PyCollection([0.5, 0.1], [1, 4], False),
            PyCollection([0.3, 0.3, 0.2, 0.1], [0, 1, 2, 3], True),
        ]
        recommendations = recommend(
            collections=collections,
            position_mask=[0.8, 0.2],
            num_rows=1,
        )
        self.assertIsInstance(recommendations, RecommendedPage)
        self.assertEqual(
            recommendations.rows,
            [RecommendedRow(collection_index=0, items=[1, 4])],
        )
        self.assertAlmostEqual(recommendations.score, 0.5 * 0.8 + 0.1 * 0.2)

    def test_recommend_beam_search(self):
        """Test that a wider beam finds a better page than greedy selection."""
        collections = [
            PyCollection([1.0, 1.0], [0, 1]),
            PyCollection([0.9, 0.9], [0, 2]),
            PyCollection([0.9, 0.9], [1, 3]),
        ]
        page = recommend(
            collections,
            position_mask=[0.5, 0.5],
            num_rows=2,
            cooling_factor=1.0,
            beam_width=2,
        )
        self.assertIsInstance(page, RecommendedPage)
        self.assertEqual(
            page.rows,
            [
                RecommendedRow(collection_index=1, items=[0, 2]),
                RecommendedRow(collection_index=2, items=[1, 3]),
            ],
        )
        self.assertAlmostEqual(page.score, 0.9 + 0.9 / 2)

    def test_recommend_zero_beam_width(self):
        """Test that zero beam width is rejected."""
        with self.assertRaises(ValueError):
            recommend([PyCollection([0.5], [0])], [1.0], 1, beam_width=0)


class TestEaseFPR(unittest.TestCase):
    """Tests for PyEaseFPR."""

    def test_recommend(self):
        """Test recommendations produced by PyEaseFPR."""
        ease_mat = [
            [0.0, 0.2, 0.9, 0.1],
            [0.2, 0.0, 0.2, 0.1],
            [0.3, 0.2, 0.0, 0.1],
            [0.1, 0.2, 0.3, 0.0],
        ]
        items_in_collections = [
            [0, 1],
            [1, 2],
            [1, 3],
            [2, 3],
        ]
        position_mask = [0.8, 0.2]
        fpr = PyEaseFPR(
            ease_mat,
            items_in_collections,
            position_mask,
            num_rows=2,
            temp_penalty=1.0,
            cooling_factor=1.0,
        )
        recommendations = fpr.recommend(history=[0])
        self.assertIsInstance(recommendations, RecommendedPage)
        self.assertEqual(
            recommendations.rows,
            [
                RecommendedRow(collection_index=1, items=[2, 1]),
                RecommendedRow(collection_index=3, items=[2, 3]),
            ],
        )
        self.assertAlmostEqual(recommendations.score, 1.13)

    def test_benchmark(self):
        """Benchmark PyEaseFPR on a synthetic dataset."""
        num_items = 10_000
        num_collections = 3000
        min_items_per_collection = 50
        max_items_per_collection = 300
        num_rows = 50

        ease_mat = np.random.random((num_items, num_items))
        items_in_collections = [
            random_indices(
                num_items, min_items_per_collection, max_items_per_collection
            )
            for _ in range(num_collections)
        ]
        position_mask = [0.8, 0.2]
        fpr = PyEaseFPR(
            ease_mat,
            items_in_collections,
            position_mask,
            num_rows=num_rows,
            temp_penalty=0.7,
            cooling_factor=0.2,
        )
        start = time.time()
        fpr.recommend(history=[0])
        elapsed = time.time() - start
        print(f"{elapsed * 1000:.2f}ms")


def random_indices(num_items: int, k_min: int, k_max: int) -> list[int]:
    """Sample between k_min and k_max unique item indices."""
    k = random.randint(k_min, k_max)
    return random.sample(range(num_items), k=k)


class TestTwoTowerFPR(unittest.TestCase):
    """Tests for PyTwoTowerFPR."""

    def test_recommend(self):
        """Test recommendations produced by PyTwoTowerFPR."""
        embeddings = [
            [0.1, 0.1],
            [0.5, 0.2],
            [0.9, 0.5],
            [0.2, 0.1],
        ]
        items_in_collections = [
            [0, 1],
            [1, 2],
            [1, 3],
            [2, 3],
        ]
        position_mask = [0.8, 0.2]
        fpr = PyTwoTowerFPR(
            embeddings,
            items_in_collections,
            position_mask,
            num_rows=2,
            temp_penalty=1.0,
            cooling_factor=1.0,
        )
        recommendations = fpr.recommend(user_embedding=[1.0, 1.0])
        self.assertIsInstance(recommendations, RecommendedPage)
        self.assertEqual(
            recommendations.rows,
            [
                RecommendedRow(collection_index=1, items=[2, 1]),
                RecommendedRow(collection_index=3, items=[2, 3]),
            ],
        )
        self.assertAlmostEqual(recommendations.score, 1.85)


if __name__ == "__main__":
    unittest.main()
