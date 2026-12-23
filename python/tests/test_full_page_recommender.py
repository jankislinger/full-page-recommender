"""Unit tests for full_page_recommender."""

import copy
import pickle
import random
import time
import unittest
from array import array

import numpy as np
from full_page_recommender import (
    Collection,
    EaseRecommender,
    RecommendedPage,
    RecommendedRow,
    TwoTowerRecommender,
    recommend,
)


class TestCollection(unittest.TestCase):
    """Tests for Collection."""

    def test_init(self):
        """Test Collection initialization."""
        Collection(scores=[0.5, 0.1], items=[1, 4], is_sorted=False)

    def test_repr(self):
        """Test that the representation can be evaluated to the same collection."""
        text = "Collection(scores=(0.5, 1e-07), items=(1, 4), is_sorted=True)"
        self.assertEqual(repr(Collection([0.5, 1e-7], [1, 4], True)), text)

    def test_properties(self):
        """Test that properties are immutable and independent of the input type."""
        for collection in [
            Collection([0.5, 0.1], [1, 4]),
            Collection((0.5, 0.1), (1, 4)),
            Collection(array("d", [0.5, 0.1]), range(1, 5, 3)),
        ]:
            self.assertEqual(collection.scores, (0.5, 0.1))
            self.assertEqual(collection.items, (1, 4))
            self.assertIs(collection.is_sorted, False)
            with self.assertRaises(AttributeError):
                setattr(collection, "items", (1,))  # noqa: B010

    def test_equality(self):
        """Test that collections are compared by value."""
        collection = Collection([0.5, 0.1], [1, 4])
        self.assertEqual(collection, Collection((0.5, 0.1), (1, 4), False))
        self.assertNotEqual(collection, Collection([0.5, 0.2], [1, 4]))
        self.assertNotEqual(collection, Collection([0.5, 0.1], [1, 3]))
        self.assertNotEqual(collection, Collection([0.5, 0.1], [1, 4], True))

    def test_to_dict(self):
        """Test conversion to built-in types."""
        data = {"scores": [0.5, 0.1], "items": [1, 4], "is_sorted": True}
        self.assertEqual(Collection(**data).to_dict(), data)

    def test_pickle_and_copy(self):
        """Test that collections survive pickling and copying."""
        collection = Collection([0.5, 0.1], [1, 4], True)
        self.assertEqual(pickle.loads(pickle.dumps(collection)), collection)
        self.assertEqual(copy.deepcopy(collection), collection)

    def test_different_lengths(self):
        """Test that scores and items of different lengths are rejected."""
        with self.assertRaisesRegex(ValueError, "same length, got 2 and 1"):
            Collection([0.5, 0.1], [1])

    def test_nan_score(self):
        """Test that NaN scores are rejected."""
        with self.assertRaisesRegex(ValueError, "NaN"):
            Collection([0.5, float("nan")], [1, 4])


class TestRecommendedPage(unittest.TestCase):
    """Tests for RecommendedPage and RecommendedRow."""

    def setUp(self):
        """Create a page with a single row."""
        self.row = RecommendedRow(collection_index=0, items=[1, 4])
        self.page = RecommendedPage(rows=[self.row], score=0.5)

    def test_equality(self):
        """Test that pages and rows are compared by value."""
        self.assertEqual(self.page, RecommendedPage([RecommendedRow(0, [1, 4])], 0.5))
        self.assertNotEqual(self.page, RecommendedPage([self.row], 0.6))
        self.assertNotEqual(self.page, RecommendedPage([], 0.5))
        self.assertNotEqual(self.row, RecommendedRow(1, [1, 4]))
        self.assertNotEqual(self.row, RecommendedRow(0, [4, 1]))
        self.assertNotEqual(self.row, (0, (1, 4)))

    def test_immutable(self):
        """Test that attributes cannot be assigned."""
        with self.assertRaises(AttributeError):
            setattr(self.page, "score", 1.0)  # noqa: B010
        with self.assertRaises(AttributeError):
            setattr(self.row, "items", (1,))  # noqa: B010

    def test_repr(self):
        """Test representations of empty and non-empty pages."""
        self.assertEqual(
            repr(RecommendedPage([], 0.0)), "RecommendedPage(rows=(), score=0.0)"
        )
        self.assertEqual(
            str(self.page),
            "RecommendedPage(\n"
            "    rows=(\n"
            "        RecommendedRow(collection_index=0, items=(1, 4)),\n"
            "    ),\n"
            "    score=0.5,\n"
            ")",
        )

    def test_to_dict(self):
        """Test conversion to built-in types."""
        self.assertEqual(
            self.page.to_dict(),
            {"rows": [{"collection_index": 0, "items": [1, 4]}], "score": 0.5},
        )

    def test_pickle_and_copy(self):
        """Test that pages survive pickling and copying."""
        self.assertEqual(pickle.loads(pickle.dumps(self.page)), self.page)
        self.assertEqual(copy.deepcopy(self.page), self.page)


class TestRecommend(unittest.TestCase):
    """Tests for the recommend function."""

    def test_recommend(self):
        """Test basic recommendation generation."""
        collections = [
            Collection([0.5, 0.1], [1, 4], False),
            Collection([0.3, 0.3, 0.2, 0.1], [0, 1, 2, 3], True),
        ]
        recommendations = recommend(
            collections=collections,
            position_mask=[0.8, 0.2],
            num_rows=1,
        )
        self.assertIsInstance(recommendations, RecommendedPage)
        self.assertEqual(
            recommendations.rows,
            (RecommendedRow(collection_index=0, items=[1, 4]),),
        )
        self.assertAlmostEqual(recommendations.score, 0.5 * 0.8 + 0.1 * 0.2)

    def test_recommend_beam_search(self):
        """Test that a wider beam finds a better page than greedy selection."""
        collections = [
            Collection([1.0, 1.0], [0, 1]),
            Collection([0.9, 0.9], [0, 2]),
            Collection([0.9, 0.9], [1, 3]),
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
            (
                RecommendedRow(collection_index=1, items=[0, 2]),
                RecommendedRow(collection_index=2, items=[1, 3]),
            ),
        )
        self.assertAlmostEqual(page.score, 0.9 + 0.9 / 2)

    def test_recommend_zero_beam_width(self):
        """Test that zero beam width is rejected."""
        with self.assertRaises(ValueError):
            recommend([Collection([0.5], [0])], [1.0], 1, beam_width=0)

    def test_temp_penalty(self):
        """Test that the score is divided by the penalty per unit of temperature."""
        collections = [Collection([1.0], [0]), Collection([0.8], [0])]
        for penalty in [1.0, 4.0, 10.0]:
            page = recommend(
                collections, [0.5], 2, temp_penalty=penalty, cooling_factor=1.0
            )
            expected = 0.5 + 0.5 * 0.8 / penalty**0.5 / 2
            self.assertAlmostEqual(page.score, expected)

    def test_default_temp_penalty(self):
        """Test that the score is divided by ten per unit of temperature by default."""
        collections = [Collection([1.0], [0]), Collection([0.8], [0])]
        page = recommend(collections, [0.5], 2, cooling_factor=1.0)
        self.assertAlmostEqual(page.score, 0.5 + 0.5 * 0.8 / 10**0.5 / 2)

    def test_invalid_temp_penalty(self):
        """Test that penalties that would not reduce the score are rejected."""
        for penalty in [0.1, 0.0, -1.0, float("nan"), float("inf")]:
            with self.assertRaisesRegex(ValueError, "temp_penalty"):
                recommend([Collection([0.5], [0])], [1.0], 1, temp_penalty=penalty)
            for recommender in [EaseRecommender, TwoTowerRecommender]:
                with self.assertRaisesRegex(ValueError, "temp_penalty"):
                    recommender(
                        [[0.0]],
                        [[0]],
                        [1.0],
                        num_rows=1,
                        temp_penalty=penalty,
                        cooling_factor=1.0,
                    )


class TestEaseRecommender(unittest.TestCase):
    """Tests for EaseRecommender."""

    def test_recommend(self):
        """Test recommendations produced by EaseRecommender."""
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
        fpr = EaseRecommender(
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
            (
                RecommendedRow(collection_index=1, items=[2, 1]),
                RecommendedRow(collection_index=3, items=[2, 3]),
            ),
        )
        self.assertAlmostEqual(recommendations.score, 1.13)

    def test_benchmark(self):
        """Benchmark EaseRecommender on a synthetic dataset."""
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
        fpr = EaseRecommender(
            ease_mat,
            items_in_collections,
            position_mask,
            num_rows=num_rows,
            temp_penalty=1 / 0.7,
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


class TestTwoTowerRecommender(unittest.TestCase):
    """Tests for TwoTowerRecommender."""

    def test_recommend(self):
        """Test recommendations produced by TwoTowerRecommender."""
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
        fpr = TwoTowerRecommender(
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
            (
                RecommendedRow(collection_index=1, items=[2, 1]),
                RecommendedRow(collection_index=3, items=[2, 3]),
            ),
        )
        self.assertAlmostEqual(recommendations.score, 1.85)


class TestRecommenderWeights(unittest.TestCase):
    """Tests for item_affinities and collection_scores on recommenders."""

    def setUp(self):
        """Set up shared fixtures for EASE and TwoTower recommenders."""
        # For history=[0]: EASE scores are [-1e9, 0.2, 0.9, 0.1]
        self.ease_mat = [
            [0.0, 0.2, 0.9, 0.1],
            [0.2, 0.0, 0.2, 0.1],
            [0.3, 0.2, 0.0, 0.1],
            [0.1, 0.2, 0.3, 0.0],
        ]
        # For user_embedding=[1.0, 1.0]: TwoTower scores are [0.2, 0.7, 1.4, 0.3]
        self.embeddings = [
            [0.1, 0.1],
            [0.5, 0.2],
            [0.9, 0.5],
            [0.2, 0.1],
        ]
        self.items_in_collections = [
            [0, 1],
            [1, 2],
            [1, 3],
            [2, 3],
        ]
        self.position_mask = [0.8, 0.2]

    def test_unit_weights_match_defaults(self):
        """Test that explicit 1.0 affinities and collection scores match defaults."""
        unit_affinities = [[1.0, 1.0] for _ in self.items_in_collections]
        unit_collection_scores = [1.0] * len(self.items_in_collections)

        ease_default = EaseRecommender(
            self.ease_mat,
            self.items_in_collections,
            self.position_mask,
            num_rows=2,
            temp_penalty=1.0,
            cooling_factor=1.0,
        )
        ease_weighted = EaseRecommender(
            self.ease_mat,
            self.items_in_collections,
            self.position_mask,
            num_rows=2,
            temp_penalty=1.0,
            cooling_factor=1.0,
            item_affinities=unit_affinities,
            collection_scores=unit_collection_scores,
        )
        self.assertEqual(ease_default.recommend([0]), ease_weighted.recommend([0]))

        tt_default = TwoTowerRecommender(
            self.embeddings,
            self.items_in_collections,
            self.position_mask,
            num_rows=2,
            temp_penalty=1.0,
            cooling_factor=1.0,
        )
        tt_weighted = TwoTowerRecommender(
            self.embeddings,
            self.items_in_collections,
            self.position_mask,
            num_rows=2,
            temp_penalty=1.0,
            cooling_factor=1.0,
            item_affinities=unit_affinities,
            collection_scores=unit_collection_scores,
        )
        self.assertEqual(
            tt_default.recommend([1.0, 1.0]), tt_weighted.recommend([1.0, 1.0])
        )

    def test_item_affinities_ease(self):
        """Test item_affinities scaling and reordering in EaseRecommender."""
        # Collection 1 [1, 2]: base [0.2, 0.9] * [1.0, 0.1] = [0.2, 0.09] -> [1, 2]
        # Collection 3 [2, 3]: base [0.9, 0.1] * [0.5, 1.0] = [0.45, 0.1] -> [2, 3]
        affinities = [
            [1.0, 1.0],
            [1.0, 0.1],
            [1.0, 1.0],
            [0.5, 1.0],
        ]
        fpr = EaseRecommender(
            self.ease_mat,
            self.items_in_collections,
            self.position_mask,
            num_rows=2,
            temp_penalty=1.0,
            cooling_factor=1.0,
            item_affinities=affinities,
        )
        page = fpr.recommend(history=[0])
        # Coll 3: 0.45*0.8 + 0.1*0.2 = 0.38
        # Coll 2: 0.2*0.8 + 0.1*0.2 = 0.18
        # Coll 1: 0.2*0.8 + 0.09*0.2 = 0.178
        self.assertEqual(
            page.rows,
            (
                RecommendedRow(collection_index=3, items=[2, 3]),
                RecommendedRow(collection_index=2, items=[1, 3]),
            ),
        )
        self.assertAlmostEqual(page.score, 0.38 + 0.18 / 2)

    def test_item_affinities_two_tower(self):
        """Test item_affinities scaling and reordering in TwoTowerRecommender."""
        # Base scores: [0.2, 0.7, 1.4, 0.3]
        # Coll 1 [1, 2] * [1.0, 0.2] -> [0.7, 0.28] -> [1, 2], row = 0.616
        # Coll 3 [2, 3] * [0.1, 1.0] -> [0.14, 0.3] -> [3, 2], row = 0.268
        # Coll 2 [1, 3] * [1.0, 1.0] -> [0.7, 0.3] -> [1, 3], row = 0.62
        affinities = [
            [1.0, 1.0],
            [1.0, 0.2],
            [1.0, 1.0],
            [0.1, 1.0],
        ]
        fpr = TwoTowerRecommender(
            self.embeddings,
            self.items_in_collections,
            self.position_mask,
            num_rows=2,
            temp_penalty=1.0,
            cooling_factor=1.0,
            item_affinities=affinities,
        )
        page = fpr.recommend(user_embedding=[1.0, 1.0])
        self.assertEqual(
            page.rows,
            (
                RecommendedRow(collection_index=2, items=[1, 3]),
                RecommendedRow(collection_index=1, items=[1, 2]),
            ),
        )
        self.assertAlmostEqual(page.score, 0.62 + 0.616 / 2)

    def test_collection_scores_and_combined_weights(self):
        """Test collection_scores alone and combined with item_affinities."""
        # TwoTower base scores: [0.2, 0.7, 1.4, 0.3]
        # Boost collection 2 ([1, 3], base row=0.62) by 10.0 -> 6.2
        # Boost collection 0 ([0, 1], base row=0.7*0.8 + 0.2*0.2 = 0.6) by 5.0 -> 3.0
        fpr = TwoTowerRecommender(
            self.embeddings,
            self.items_in_collections,
            self.position_mask,
            num_rows=2,
            temp_penalty=1.0,
            cooling_factor=1.0,
            collection_scores=[5.0, 1.0, 10.0, 1.0],
        )
        page = fpr.recommend(user_embedding=[1.0, 1.0])
        self.assertEqual(
            page.rows,
            (
                RecommendedRow(collection_index=2, items=[1, 3]),
                RecommendedRow(collection_index=0, items=[1, 0]),
            ),
        )
        self.assertAlmostEqual(page.score, 6.2 + 3.0 / 2)

        # Combine with item_affinities on coll 2:
        # [0.5, 1.0] -> [0.35, 0.3] * 10.0 = [3.5, 3.0]
        # Row 0 (coll 2): 3.5*0.8 + 3.0*0.2 = 3.4
        # Row 1 (coll 0): 3.0 / 2 = 1.5
        fpr_combined = TwoTowerRecommender(
            self.embeddings,
            self.items_in_collections,
            self.position_mask,
            num_rows=2,
            temp_penalty=1.0,
            cooling_factor=1.0,
            item_affinities=[[1.0, 1.0], [1.0, 1.0], [0.5, 1.0], [1.0, 1.0]],
            collection_scores=[5.0, 1.0, 10.0, 1.0],
        )
        page_combined = fpr_combined.recommend(user_embedding=[1.0, 1.0])
        self.assertEqual(
            page_combined.rows,
            (
                RecommendedRow(collection_index=2, items=[1, 3]),
                RecommendedRow(collection_index=0, items=[1, 0]),
            ),
        )
        self.assertAlmostEqual(page_combined.score, 3.4 + 3.0 / 2)

    def test_invalid_weights_raise_value_error(self):
        """Test that invalid item_affinities and collection_scores are rejected."""
        for cls in [EaseRecommender, TwoTowerRecommender]:
            # Outer length mismatch
            with self.assertRaisesRegex(ValueError, "item_affinities"):
                cls(
                    [[0.0]],
                    [[0]],
                    [1.0],
                    num_rows=1,
                    temp_penalty=1.0,
                    cooling_factor=1.0,
                    item_affinities=[[1.0], [1.0]],
                )
            # Inner length mismatch
            with self.assertRaisesRegex(ValueError, "item_affinities"):
                cls(
                    [[0.0]],
                    [[0]],
                    [1.0],
                    num_rows=1,
                    temp_penalty=1.0,
                    cooling_factor=1.0,
                    item_affinities=[[1.0, 0.5]],
                )
            # Out-of-range or non-finite affinities
            for bad_affinity in [0.0, -0.5, 1.1, float("nan"), float("inf")]:
                with self.assertRaisesRegex(ValueError, "item_affinities"):
                    cls(
                        [[0.0]],
                        [[0]],
                        [1.0],
                        num_rows=1,
                        temp_penalty=1.0,
                        cooling_factor=1.0,
                        item_affinities=[[bad_affinity]],
                    )
            # Collection scores length mismatch
            with self.assertRaisesRegex(ValueError, "collection_scores"):
                cls(
                    [[0.0]],
                    [[0]],
                    [1.0],
                    num_rows=1,
                    temp_penalty=1.0,
                    cooling_factor=1.0,
                    collection_scores=[1.0, 2.0],
                )
            # Non-positive or non-finite collection scores
            for bad_score in [0.0, -1.0, float("nan"), float("inf")]:
                with self.assertRaisesRegex(ValueError, "collection_scores"):
                    cls(
                        [[0.0]],
                        [[0]],
                        [1.0],
                        num_rows=1,
                        temp_penalty=1.0,
                        cooling_factor=1.0,
                        collection_scores=[bad_score],
                    )


if __name__ == "__main__":
    unittest.main()
