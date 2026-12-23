use crate::ranker::Ranker;

pub struct TwoTowerRanker {
    embeddings: Vec<Vec<f64>>,
}

impl TwoTowerRanker {
    pub fn new(embeddings: Vec<Vec<f64>>) -> Self {
        Self { embeddings }
    }
}

impl Ranker for TwoTowerRanker {
    type Input = [f64];

    fn rank_items(&self, user_embedding: &Self::Input) -> Vec<f64> {
        self.embeddings
            .iter()
            .map(|item_emb| {
                item_emb
                    .iter()
                    .zip(user_embedding.iter())
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ranker::CollectionDefinition;

    #[test]
    fn test_two_tower_rank_items() {
        let ranker = TwoTowerRanker::new(vec![
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 1.0],
            vec![-1.0, 0.5],
        ]);
        let user_embedding = vec![0.5, 2.0];
        let scores = ranker.rank_items(&user_embedding);
        assert_eq!(scores, vec![0.5, 2.0, 2.5, 0.5]);
    }

    #[test]
    fn test_two_tower_recommend_page() {
        let ranker = TwoTowerRanker::new(vec![
            vec![0.1, 0.1], // score = 0.2
            vec![0.5, 0.2], // score = 0.7
            vec![0.9, 0.5], // score = 1.4
            vec![0.2, 0.1], // score = 0.3
        ]);
        let user_embedding = vec![1.0, 1.0];
        let collections = vec![
            CollectionDefinition::new(&[0, 1], false),
            CollectionDefinition::new(&[1, 2], false),
            CollectionDefinition::new(&[1, 3], false),
            CollectionDefinition::new(&[2, 3], false),
        ];
        let position_mask = vec![0.8, 0.2];

        let (recommendations, score) =
            ranker.recommend_page(&user_embedding, &collections, &position_mask, 2, 1.0, 1.0);

        assert_eq!(recommendations.len(), 2);
        assert_eq!(recommendations[0], (1, vec![2, 1]));
        assert_eq!(recommendations[1], (3, vec![2, 3]));
        // Row 0: 1.4*0.8 + 0.7*0.2 = 1.26; Row 1: (1.4*0.8 + 0.3*0.2) / 2 = 0.59
        assert!((score - 1.85).abs() < 1e-12);
    }
}
