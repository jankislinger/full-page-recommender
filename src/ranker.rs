use crate::collection::Collection;
use crate::recommender_state::RecommenderState;
use std::sync::Arc;

pub trait Ranker {
    type Input: ?Sized;
    fn rank_items(&self, inputs: &Self::Input) -> Vec<f64>;

    fn recommend_page(
        &self,
        inputs: &Self::Input,
        collections: &[CollectionDefinition],
        position_mask: &[f64],
        num_rows: usize,
        temp_penalty: f64,
        cooling_factor: f64,
    ) -> (Vec<(usize, Vec<usize>)>, f64) {
        let item_scores = self.rank_items(inputs);
        let collections = score_collections(collections, &item_scores);
        let mut rs = RecommenderState::new(&collections, position_mask.into());
        rs.recommend_page(num_rows, temp_penalty, cooling_factor)
    }
}

pub struct CollectionDefinition {
    items: Arc<[usize]>,
    weights: Option<Arc<[f64]>>,
    collection_score: f64,
    is_sorted: bool,
}

impl CollectionDefinition {
    pub fn new(items: &[usize], is_sorted: bool) -> Self {
        let items = Arc::from(items);
        Self {
            items,
            weights: None,
            collection_score: 1.0,
            is_sorted,
        }
    }

    pub fn with_weights(
        items: &[usize],
        affinities: Option<&[f64]>,
        collection_score: f64,
        is_sorted: bool,
    ) -> Self {
        let weights = affinities.map(|affs| {
            assert_eq!(
                affs.len(),
                items.len(),
                "affinities and items must have the same length"
            );
            let combined: Vec<f64> = affs.iter().map(|&a| a * collection_score).collect();
            Arc::from(combined)
        });
        Self {
            items: Arc::from(items),
            weights,
            collection_score,
            is_sorted,
        }
    }
}

impl CollectionDefinition {
    fn as_collection(&self, scores: &[f64]) -> Collection {
        let scores: Vec<f64> = if let Some(weights) = &self.weights {
            self.items
                .iter()
                .zip(weights.iter())
                .map(|(&i, &w)| scores[i] * w)
                .collect()
        } else if self.collection_score != 1.0 {
            self.items
                .iter()
                .map(|&i| scores[i] * self.collection_score)
                .collect()
        } else {
            self.items.iter().map(|&i| scores[i]).collect()
        };
        Collection::new(&scores, &self.items, self.is_sorted)
    }
}

fn score_collections(collections: &[CollectionDefinition], item_scores: &[f64]) -> Vec<Collection> {
    collections
        .iter()
        .map(|c| c.as_collection(item_scores))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct LinearRanker {
        num_items: usize,
    }

    impl Ranker for LinearRanker {
        type Input = ();
        fn rank_items(&self, _: &Self::Input) -> Vec<f64> {
            let n = self.num_items as f64;
            (0..self.num_items).map(|x| x as f64 / n).collect()
        }
    }

    #[test]
    fn test_dummy_ranker() {
        let ranker = LinearRanker { num_items: 10 };
        let collections = vec![
            CollectionDefinition::new(&[0, 1, 2, 3], false),
            CollectionDefinition::new(&[5, 6, 7, 8], false),
            CollectionDefinition::new(&[7, 8, 9], false),
        ];
        let position_mask = vec![0.8, 0.2];
        let (recommendations, score) =
            ranker.recommend_page(&(), &collections, &position_mask, 1, 0.7, 0.7);
        assert_eq!(recommendations.len(), 1);
        assert_eq!(recommendations[0].0, 2);
        assert_eq!(recommendations[0].1, vec![9, 8]);
        assert!((score - (0.9 * 0.8 + 0.8 * 0.2)).abs() < 1e-12);
    }

    #[test]
    fn test_collection_definition_with_affinities() {
        let ranker = LinearRanker { num_items: 10 };
        // Item 9 has score 0.9, item 8 has 0.8, item 7 has 0.7.
        // With affinities [1.0, 1.0, 0.5], effective scores are [0.7, 0.8, 0.45].
        let collections = vec![CollectionDefinition::with_weights(
            &[7, 8, 9],
            Some(&[1.0, 1.0, 0.5]),
            1.0,
            false,
        )];
        let position_mask = vec![0.8, 0.2];
        let (recommendations, score) =
            ranker.recommend_page(&(), &collections, &position_mask, 1, 1.0, 1.0);
        assert_eq!(recommendations, vec![(0, vec![8, 7])]);
        assert!((score - (0.8 * 0.8 + 0.7 * 0.2)).abs() < 1e-12);
    }

    #[test]
    fn test_collection_definition_with_collection_score_and_affinities() {
        let ranker = LinearRanker { num_items: 10 };
        let collections = vec![
            // Base scores [0.1, 0.2], collection_score = 10.0 -> [1.0, 2.0]
            CollectionDefinition::with_weights(&[1, 2], None, 10.0, false),
            // Base scores [0.8, 0.9], affinities [1.0, 0.5], collection_score = 2.0 -> [1.6, 0.9]
            CollectionDefinition::with_weights(&[8, 9], Some(&[1.0, 0.5]), 2.0, false),
        ];
        let position_mask = vec![0.8, 0.2];
        let (recommendations, score) =
            ranker.recommend_page(&(), &collections, &position_mask, 2, 1.0, 1.0);
        assert_eq!(recommendations, vec![(0, vec![2, 1]), (1, vec![8, 9])]);
        let row0 = 2.0 * 0.8 + 1.0 * 0.2;
        let row1 = (1.6 * 0.8 + 0.9 * 0.2) / 2.0;
        assert!((score - (row0 + row1)).abs() < 1e-12);
    }
}
