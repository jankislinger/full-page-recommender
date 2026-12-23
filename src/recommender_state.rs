use crate::collection::{rev_cmp_float, Collection};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

pub struct RecommenderState {
    collections: Arc<[Collection]>,
    is_available: Vec<bool>,
    max_scores: Vec<f64>,
    position_mask: Vec<f64>,
    indices: Vec<usize>,
    item_temps: Vec<f64>,
}

/// Partially built page together with the state needed to extend it.
#[derive(Clone)]
struct Beam {
    is_available: Vec<bool>,
    item_temps: Vec<f64>,
    rows: Vec<(usize, Arc<[usize]>)>,
    score: f64,
}

/// Extension of the page at index `parent` by the collection at index `collection`.
struct Candidate {
    parent: usize,
    collection: usize,
    score: f64,
}

impl Candidate {
    /// Order by decreasing score, then by the order of beams and collections.
    fn cmp_rank(&self, other: &Self) -> Ordering {
        rev_cmp_float(&self.score, &other.score)
            .then(self.parent.cmp(&other.parent))
            .then(self.collection.cmp(&other.collection))
    }
}

/// The best candidates found so far, shared by threads searching different beams.
struct TopCandidates {
    best: Mutex<Vec<Candidate>>,
    /// Bits of the worst kept score, negative infinity until the list is full.
    /// It never decreases, so a stale value only makes pruning less effective.
    threshold: AtomicU64,
    beam_width: usize,
}

impl TopCandidates {
    fn new(beam_width: usize) -> Self {
        Self {
            best: Mutex::new(Vec::new()),
            threshold: AtomicU64::new(f64::NEG_INFINITY.to_bits()),
            beam_width,
        }
    }

    fn threshold(&self) -> f64 {
        f64::from_bits(self.threshold.load(AtomicOrdering::Relaxed))
    }

    fn insert(&self, candidate: Candidate) {
        // Ties with the threshold must be resolved under the lock.
        if candidate.score < self.threshold() {
            return;
        }
        let mut best = self.best.lock().expect("Lock must not be poisoned");
        let position = best.partition_point(|c| c.cmp_rank(&candidate).is_lt());
        if position == self.beam_width {
            return;
        }
        best.insert(position, candidate);
        best.truncate(self.beam_width);
        if best.len() == self.beam_width {
            let worst = best[self.beam_width - 1].score;
            self.threshold
                .store(worst.to_bits(), AtomicOrdering::Relaxed);
        }
    }

    fn into_vec(self) -> Vec<Candidate> {
        self.best.into_inner().expect("Lock must not be poisoned")
    }
}

impl RecommenderState {
    pub fn new(collections: &[Collection], position_mask: Vec<f64>) -> Self {
        let num_items = guess_num_items(collections);
        let mut scored_collections: Vec<(usize, f64, &Collection)> = collections
            .par_iter()
            .enumerate()
            .map(|(i, c)| (i, c.potential(&position_mask), c))
            .collect();
        scored_collections.sort_by(rev_cmp_second_element);

        let indices = scored_collections.iter().map(|&(i, _, _)| i).collect();
        let max_scores = scored_collections.iter().map(|&(_, s, _)| s).collect();
        let collections: Vec<Collection> = scored_collections
            .into_iter()
            .map(|(_, _, c)| c.clone())
            .collect();
        let num_collections = collections.len();
        let collections = collections.into();

        Self {
            collections,
            is_available: vec![true; num_collections],
            max_scores,
            position_mask,
            indices,
            item_temps: vec![0.0; num_items],
        }
    }

    pub fn recommend_page(
        &mut self,
        num_rows: usize,
        temp_penalty: f64,
        cooling_factor: f64,
    ) -> (Vec<(usize, Vec<usize>)>, f64) {
        let mut rows = Vec::with_capacity(num_rows);
        let mut page_score = 0.0;
        for row_idx in 0..num_rows {
            let Some((coll_idx, items, row_score)) =
                self.emit_recommendation(temp_penalty, cooling_factor)
            else {
                break;
            };
            page_score += row_score / (1.0 + row_idx as f64);
            rows.push((coll_idx, items));
        }
        (rows, page_score)
    }

    /// Recommend a page using beam search.
    ///
    /// After each row, only the `beam_width` partial pages with the highest
    /// cumulative score are kept. Returns the best page found.
    pub fn recommend_page_beam(
        &self,
        num_rows: usize,
        temp_penalty: f64,
        cooling_factor: f64,
        beam_width: usize,
    ) -> (Vec<(usize, Vec<usize>)>, f64) {
        assert!(beam_width > 0, "Beam width must be positive");

        let mut beams = vec![Beam {
            is_available: self.is_available.clone(),
            item_temps: self.item_temps.clone(),
            rows: Vec::new(),
            score: 0.0,
        }];
        for row_idx in 0..num_rows {
            let row_discount = 1.0 + row_idx as f64;
            let candidates =
                self.find_best_candidates(&beams, row_discount, temp_penalty, beam_width);
            if candidates.is_empty() {
                break;
            }
            beams = candidates
                .par_iter()
                .map(|c| self.extend_beam(&beams[c.parent], c, temp_penalty, cooling_factor))
                .collect();
        }

        // Beams are ordered by score, the best one is always the first.
        let best = beams.swap_remove(0);
        let rows = best
            .rows
            .into_iter()
            .map(|(coll_idx, items)| (coll_idx, items.to_vec()))
            .collect();
        (rows, best.score)
    }

    /// Find the best extensions across all beams, ordered by decreasing score.
    ///
    /// Ties are resolved by the order of beams and then the order of collections.
    fn find_best_candidates(
        &self,
        beams: &[Beam],
        row_discount: f64,
        temp_penalty: f64,
        beam_width: usize,
    ) -> Vec<Candidate> {
        let top = TopCandidates::new(beam_width);
        let search =
            |(parent, beam)| self.search_beam(parent, beam, row_discount, temp_penalty, &top);
        if beams.len() == 1 {
            beams.iter().enumerate().for_each(search);
        } else {
            beams.par_iter().enumerate().for_each(search);
        }
        top.into_vec()
    }

    /// Offer extensions of a single beam to the shared list of top candidates.
    fn search_beam(
        &self,
        parent: usize,
        beam: &Beam,
        row_discount: f64,
        temp_penalty: f64,
        top: &TopCandidates,
    ) {
        for (i, coll) in self.collections.iter().enumerate() {
            if !beam.is_available[i] {
                continue;
            }
            // Prune only strictly worse candidates so that the resolution of ties
            // does not depend on the timing of threads.
            if beam.score + self.max_scores[i] / row_discount < top.threshold() {
                break;
            }
            let row_score = coll.score(&beam.item_temps, &self.position_mask, temp_penalty);
            top.insert(Candidate {
                parent,
                collection: i,
                score: beam.score + row_score / row_discount,
            });
        }
    }

    fn extend_beam(
        &self,
        parent: &Beam,
        candidate: &Candidate,
        temp_penalty: f64,
        cooling_factor: f64,
    ) -> Beam {
        let i = candidate.collection;
        let mut beam = parent.clone();
        let items = self.collections[i].recommend_indices(
            &beam.item_temps,
            self.position_mask.len(),
            temp_penalty,
        );
        beam.is_available[i] = false;
        heat_items(
            &mut beam.item_temps,
            &items,
            &self.position_mask,
            cooling_factor,
        );
        beam.rows.push((self.indices[i], items.into()));
        beam.score = candidate.score;
        beam
    }

    fn emit_recommendation(
        &mut self,
        temp_penalty: f64,
        cooling_factor: f64,
    ) -> Option<(usize, Vec<usize>, f64)> {
        let (i, row_score) = self.find_best_collection(temp_penalty)?;
        let coll_idx = self.indices[i];
        let collection = &self.collections.as_ref()[i];
        let items =
            collection.recommend_indices(&self.item_temps, self.position_mask.len(), temp_penalty);
        self.is_available[i] = false;
        self.update_temperatures(&items, cooling_factor);
        Some((coll_idx, items, row_score))
    }

    fn update_temperatures(&mut self, items: &[usize], cooling_factor: f64) {
        heat_items(
            &mut self.item_temps,
            items,
            &self.position_mask,
            cooling_factor,
        );
    }

    fn find_best_collection(&self, temp_penalty: f64) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for (i, coll) in self.collections.iter().enumerate() {
            if !self.is_available[i] {
                continue;
            }

            if let Some((_, best_val)) = best {
                if best_val >= self.max_scores[i] {
                    break;
                }
            }

            let score = coll.score(&self.item_temps, &self.position_mask, temp_penalty);
            best = match best {
                Some((_, best_val)) if score > best_val => Some((i, score)),
                None => Some((i, score)),
                _ => best,
            };
        }
        best
    }
}

fn heat_items(
    item_temps: &mut [f64],
    items: &[usize],
    position_mask: &[f64],
    cooling_factor: f64,
) {
    for temp in item_temps.iter_mut() {
        *temp *= cooling_factor;
    }
    for (&item, &weight) in items.iter().zip(position_mask.iter()) {
        item_temps[item] += weight;
    }
}

fn guess_num_items(collections: &[Collection]) -> usize {
    collections
        .iter()
        .flat_map(|x| x.iter_items())
        .max()
        .map(|x| x + 1)
        .unwrap_or(0)
}

fn rev_cmp_second_element<T, U>(a: &(T, f64, U), b: &(T, f64, U)) -> Ordering {
    rev_cmp_float(&a.1, &b.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommendations_for_one_row() {
        let mut state = RecommenderState::new(
            &vec![
                Collection::new(&[0.1, 0.2], &[0, 1], false),
                Collection::new(&[0.5, 0.9, 0.2], &[2, 3, 1], false),
            ],
            vec![0.6, 0.3, 0.1],
        );
        let (collection_idx, items, row_score) = state.emit_recommendation(0.1, 0.0).unwrap();
        assert_eq!(collection_idx, 1);
        assert_eq!(&items, &[3, 2, 1]);
        assert!((row_score - (0.9 * 0.6 + 0.5 * 0.3 + 0.2 * 0.1)).abs() < 1e-12);
    }

    #[test]
    fn recommend_single_sorted_collection() {
        let coll_items = vec![0, 1, 2];
        let mut state = RecommenderState::new(
            &vec![Collection::new(&[0.1, 0.9, 0.4], &coll_items, true)],
            vec![0.6, 0.3, 0.1],
        );
        let (_, recom_items, row_score) = state.emit_recommendation(0.1, 0.0).unwrap();
        assert_eq!(&recom_items, &coll_items);
        assert!((row_score - (0.1 * 0.6 + 0.9 * 0.3 + 0.4 * 0.1)).abs() < 1e-12);
    }

    #[test]
    fn recommend_page_with_deduplication() {
        let mut state = RecommenderState::new(
            &vec![
                Collection::new(&[0.92, 0.91, 0.90], &[0, 1, 2], false),
                Collection::new(&[0.35, 0.31, 0.30], &[0, 3, 4], false),
                Collection::new(&[0.32, 0.31, 0.30], &[5, 6, 7], false),
            ],
            vec![0.6, 0.3, 0.1],
        );
        let (rows, score) = state.recommend_page(3, 0.1, 0.85);
        let expected = vec![(0, vec![0, 1, 2]), (2, vec![5, 6, 7]), (1, vec![3, 4, 0])];
        assert_eq!(&rows, &expected);

        let row0 = 0.92 * 0.6 + 0.91 * 0.3 + 0.90 * 0.1;
        let row1 = 0.32 * 0.6 + 0.31 * 0.3 + 0.30 * 0.1;
        let row2 = 0.31 * 0.6 + 0.30 * 0.3 + (0.35 * 0.1_f64.powf(0.6 * 0.85)) * 0.1;
        let expected_score = row0 / 1.0 + row1 / 2.0 + row2 / 3.0;
        assert!((score - expected_score).abs() < 1e-12);
    }

    #[test]
    fn temperature_increases_by_position_mask_weight() {
        let mut state = RecommenderState::new(
            &[Collection::new(&[0.9, 0.5, 0.1], &[0, 1, 2], false)],
            vec![0.6, 0.3, 0.1],
        );
        state.emit_recommendation(0.1, 0.5).unwrap();
        assert_eq!(state.item_temps, vec![0.6, 0.3, 0.1]);

        heat_items(&mut state.item_temps, &[2, 0], &[0.6, 0.3, 0.1], 0.5);
        assert!((state.item_temps[0] - (0.6 * 0.5 + 0.3)).abs() < 1e-12);
        assert!((state.item_temps[1] - (0.3 * 0.5)).abs() < 1e-12);
        assert!((state.item_temps[2] - (0.1 * 0.5 + 0.6)).abs() < 1e-12);
    }

    /// Collections with overlapping items and deterministic pseudo-random scores.
    fn overlapping_collections(num_collections: usize) -> Vec<Collection> {
        (0..num_collections)
            .map(|c| {
                let items: Vec<usize> = (0..4).map(|i| (c * 3 + i * 5) % 11).collect();
                let scores: Vec<f64> = (0..4)
                    .map(|i| ((c * 37 + i * 53 + 17) % 101) as f64 / 101.0)
                    .collect();
                Collection::new(&scores, &items, c % 3 == 0)
            })
            .collect()
    }

    /// Best score over all ordered selections of `num_rows` collections.
    fn brute_force_score(
        collections: &[Collection],
        position_mask: &[f64],
        num_rows: usize,
        used: &mut Vec<usize>,
        item_temps: &[f64],
    ) -> f64 {
        if used.len() == num_rows {
            return 0.0;
        }
        let mut best = f64::NEG_INFINITY;
        for (i, coll) in collections.iter().enumerate() {
            if used.contains(&i) {
                continue;
            }
            let row_score = coll.score(item_temps, position_mask, 0.1) / (1.0 + used.len() as f64);
            let items = coll.recommend_indices(item_temps, position_mask.len(), 0.1);
            let mut next_temps: Vec<f64> = item_temps.iter().map(|t| t * 0.85).collect();
            for (item, &weight) in items.into_iter().zip(position_mask.iter()) {
                next_temps[item] += weight;
            }
            used.push(i);
            let rest = brute_force_score(collections, position_mask, num_rows, used, &next_temps);
            used.pop();
            best = best.max(row_score + rest);
        }
        best
    }

    #[test]
    fn beam_search_beats_greedy() {
        // The first collection is the best one but it overlaps with both others.
        let collections = vec![
            Collection::new(&[1.0, 1.0], &[0, 1], false),
            Collection::new(&[0.9, 0.9], &[0, 2], false),
            Collection::new(&[0.9, 0.9], &[1, 3], false),
        ];
        let position_mask = vec![0.5, 0.5];

        let mut state = RecommenderState::new(&collections, position_mask.clone());
        let (greedy_rows, greedy_score) = state.recommend_page(2, 0.1, 1.0);
        assert_eq!(greedy_rows[0].0, 0);
        // Row 0: 1.0; Row 1: (0.9*0.5 + (0.9 * 0.1^0.5)*0.5) / 2
        let expected_greedy = 1.0 + (0.9 * 0.5 + (0.9 * 0.1_f64.powf(0.5)) * 0.5) / 2.0;
        assert!((greedy_score - expected_greedy).abs() < 1e-12);

        let state = RecommenderState::new(&collections, position_mask);
        let (rows, score) = state.recommend_page_beam(2, 0.1, 1.0, 2);
        assert_eq!(rows, vec![(1, vec![0, 2]), (2, vec![1, 3])]);
        // Row 0: 0.9; Row 1: 0.9 / 2
        assert!((score - 1.35).abs() < 1e-12);
    }

    #[test]
    fn beam_search_with_unit_width_is_greedy() {
        let collections = overlapping_collections(20);
        let mut state = RecommenderState::new(&collections, vec![0.6, 0.3, 0.1]);
        let beam_page = state.recommend_page_beam(10, 0.1, 0.85, 1);
        let greedy_page = state.recommend_page(10, 0.1, 0.85);
        assert_eq!(beam_page, greedy_page);
    }

    #[test]
    fn wide_beam_search_is_exhaustive() {
        let collections = overlapping_collections(6);
        let position_mask = vec![0.6, 0.3, 0.1];
        let expected =
            brute_force_score(&collections, &position_mask, 4, &mut Vec::new(), &[0.0; 11]);

        let state = RecommenderState::new(&collections, position_mask);
        let (rows, score) = state.recommend_page_beam(4, 0.1, 0.85, 1_000);
        assert_eq!(rows.len(), 4);
        assert!((score - expected).abs() < 1e-12);
    }

    fn recommend_with_threads(
        collections: &[Collection],
        num_threads: usize,
        beam_width: usize,
    ) -> (Vec<(usize, Vec<usize>)>, f64) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .unwrap();
        pool.install(|| {
            RecommenderState::new(collections, vec![0.6, 0.3, 0.1])
                .recommend_page_beam(10, 0.1, 0.85, beam_width)
        })
    }

    #[test]
    fn beam_search_does_not_depend_on_num_threads() {
        let collections = overlapping_collections(40);
        for beam_width in [1, 2, 3, 8, 32] {
            let expected = recommend_with_threads(&collections, 1, beam_width);
            let actual = recommend_with_threads(&collections, 8, beam_width);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn beam_search_resolves_ties_deterministically() {
        // Each collection is present four times, so most candidates are tied.
        let collections = vec![overlapping_collections(8); 4].concat();
        for beam_width in [2, 5, 16] {
            let expected = recommend_with_threads(&collections, 1, beam_width);
            for _ in 0..50 {
                let actual = recommend_with_threads(&collections, 8, beam_width);
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn beam_search_with_more_rows_than_collections() {
        let state = RecommenderState::new(&overlapping_collections(3), vec![0.6, 0.3, 0.1]);
        let (rows, _) = state.recommend_page_beam(10, 0.1, 0.85, 2);
        let mut indices: Vec<usize> = rows.iter().map(|&(i, _)| i).collect();
        indices.sort();
        assert_eq!(indices, vec![0, 1, 2]);
    }
}
