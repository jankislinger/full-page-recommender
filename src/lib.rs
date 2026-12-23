use crate::collection::Collection;
use crate::models::ease::EaseRanker;
use crate::models::two_tower::TwoTowerRanker;
use crate::ranker::{CollectionDefinition, Ranker};
use crate::recommender_state::RecommenderState;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::sync::Arc;

mod collection;
pub mod models;
pub mod ranker;
mod recommender_state;

fn check_temp_penalty(temp_penalty: f64) -> PyResult<()> {
    if !temp_penalty.is_finite() || temp_penalty < 1.0 {
        return Err(PyValueError::new_err(format!(
            "temp_penalty must be a finite number of at least 1, got {temp_penalty}"
        )));
    }
    Ok(())
}

fn build_collection_definitions(
    items_in_collections: &[Vec<usize>],
    item_affinities: Option<&[Vec<f64>]>,
    collection_scores: Option<&[f64]>,
) -> PyResult<Vec<CollectionDefinition>> {
    if let Some(affinities) = item_affinities {
        if affinities.len() != items_in_collections.len() {
            return Err(PyValueError::new_err(format!(
                "item_affinities and items_in_collections must have the same length, got {} and {}",
                affinities.len(),
                items_in_collections.len()
            )));
        }
        for (idx, (items, affs)) in items_in_collections
            .iter()
            .zip(affinities.iter())
            .enumerate()
        {
            if affs.len() != items.len() {
                return Err(PyValueError::new_err(format!(
                    "item_affinities[{idx}] and items_in_collections[{idx}] must have the same length, got {} and {}",
                    affs.len(),
                    items.len()
                )));
            }
            for &val in affs {
                if !val.is_finite() || val <= 0.0 || val > 1.0 {
                    return Err(PyValueError::new_err(format!(
                        "item_affinities values must be finite numbers in (0, 1], got {val}"
                    )));
                }
            }
        }
    }

    if let Some(scores) = collection_scores {
        if scores.len() != items_in_collections.len() {
            return Err(PyValueError::new_err(format!(
                "collection_scores and items_in_collections must have the same length, got {} and {}",
                scores.len(),
                items_in_collections.len()
            )));
        }
        for &val in scores {
            if !val.is_finite() || val <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "collection_scores values must be finite positive numbers, got {val}"
                )));
            }
        }
    }

    let collections = items_in_collections
        .iter()
        .enumerate()
        .map(|(i, items)| {
            let affs = item_affinities.map(|a| a[i].as_slice());
            let coll_score = collection_scores.map_or(1.0, |s| s[i]);
            CollectionDefinition::with_weights(items, affs, coll_score, false)
        })
        .collect();
    Ok(collections)
}

fn into_recommended_page(
    py: Python<'_>,
    rows: Vec<(usize, Vec<usize>)>,
    score: f64,
) -> PyResult<RecommendedPage> {
    let rows = rows
        .into_iter()
        .map(|(collection_index, items)| {
            Py::new(py, RecommendedRow::py_new(py, collection_index, items)?)
        })
        .collect::<PyResult<_>>()?;
    RecommendedPage::py_new(py, rows, score)
}

/// A single recommended row on a full page.
///
/// Args:
///     collection_index (int): Index of the recommended collection.
///     items (Sequence[int]): Ordered indices of the recommended items in the row.
///
/// Examples:
///     >>> row = RecommendedRow(collection_index=0, items=[1, 4])
///     >>> row.items
///     (1, 4)
#[pyclass(module = "full_page_recommender", frozen)]
struct RecommendedRow {
    /// Index of the recommended collection.
    #[pyo3(get)]
    collection_index: usize,
    /// Ordered indices of the recommended items in the row.
    #[pyo3(get)]
    items: Py<PyTuple>,
}

#[pymethods]
impl RecommendedRow {
    #[new]
    fn py_new(py: Python<'_>, collection_index: usize, items: Vec<usize>) -> PyResult<Self> {
        Ok(Self {
            collection_index,
            items: PyTuple::new(py, items)?.unbind(),
        })
    }

    /// Convert the row to a dictionary of built-in types.
    ///
    /// Returns:
    ///     dict[str, Any]: Dictionary with keys `collection_index` and `items`.
    ///
    /// Examples:
    ///     >>> RecommendedRow(collection_index=0, items=[1, 4]).to_dict()
    ///     {'collection_index': 0, 'items': [1, 4]}
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("collection_index", self.collection_index)?;
        dict.set_item("items", self.items.bind(py).to_list())?;
        Ok(dict)
    }

    fn __eq__(&self, py: Python<'_>, other: &Self) -> PyResult<bool> {
        Ok(self.collection_index == other.collection_index
            && self.items.bind(py).eq(other.items.bind(py))?)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "RecommendedRow(collection_index={}, items={})",
            self.collection_index,
            self.items.bind(py).repr()?
        ))
    }

    /// Support pickling and copying.
    fn __getnewargs__(&self, py: Python<'_>) -> (usize, Py<PyTuple>) {
        (self.collection_index, self.items.clone_ref(py))
    }
}

/// A full-page recommendation consisting of ordered rows.
///
/// Args:
///     rows (Sequence[RecommendedRow]): Ordered recommended rows on the page.
///     score (float): Discounted sum of the recommended row scores.
///
/// Examples:
///     >>> page = RecommendedPage(rows=[RecommendedRow(0, [1, 4])], score=0.42)
///     >>> page.rows
///     (RecommendedRow(collection_index=0, items=(1, 4)),)
#[pyclass(module = "full_page_recommender", frozen)]
struct RecommendedPage {
    /// Ordered recommended rows on the page.
    #[pyo3(get)]
    rows: Py<PyTuple>,
    /// Discounted sum of the recommended row scores.
    #[pyo3(get)]
    score: f64,
}

#[pymethods]
impl RecommendedPage {
    #[new]
    fn py_new(py: Python<'_>, rows: Vec<Py<RecommendedRow>>, score: f64) -> PyResult<Self> {
        Ok(Self {
            rows: PyTuple::new(py, rows)?.unbind(),
            score,
        })
    }

    /// Convert the page and its rows to dictionaries of built-in types.
    ///
    /// Returns:
    ///     dict[str, Any]: Dictionary with keys `rows` and `score`.
    ///
    /// Examples:
    ///     >>> RecommendedPage([RecommendedRow(0, [1, 4])], score=0.42).to_dict()
    ///     {'rows': [{'collection_index': 0, 'items': [1, 4]}], 'score': 0.42}
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let rows = self
            .rows
            .bind(py)
            .iter()
            .map(|row| row.cast::<RecommendedRow>()?.get().to_dict(py))
            .collect::<PyResult<Vec<_>>>()?;
        let dict = PyDict::new(py);
        dict.set_item("rows", rows)?;
        dict.set_item("score", self.score)?;
        Ok(dict)
    }

    fn __eq__(&self, py: Python<'_>, other: &Self) -> PyResult<bool> {
        Ok(self.score == other.score && self.rows.bind(py).eq(other.rows.bind(py))?)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let score = self.score.into_pyobject(py)?.repr()?;
        let rows = self.rows.bind(py);
        if rows.is_empty() {
            return Ok(format!("RecommendedPage(rows=(), score={score})"));
        }
        let mut formatted_rows = String::new();
        for row in rows.iter() {
            formatted_rows.push_str(&format!("        {},\n", row.repr()?));
        }
        Ok(format!(
            "RecommendedPage(\n    rows=(\n{formatted_rows}    ),\n    score={score},\n)"
        ))
    }

    /// Support pickling and copying.
    fn __getnewargs__(&self, py: Python<'_>) -> (Py<PyTuple>, f64) {
        (self.rows.clone_ref(py), self.score)
    }
}

/// A collection of scored items that can be recommended as a single row.
///
/// Args:
///     scores (Sequence[float]): Score of each item, aligned with `items`.
///     items (Sequence[int]): Non-negative item indices.
///     is_sorted (bool): Whether the item order is fixed. If false, items are
///         ordered by their score when recommended.
///
/// Raises:
///     ValueError: If `scores` and `items` differ in length or a score is NaN.
///
/// Examples:
///     >>> Collection(scores=[0.5, 0.1], items=[1, 4])
///     Collection(scores=(0.5, 0.1), items=(1, 4), is_sorted=False)
#[pyclass(name = "Collection", module = "full_page_recommender", frozen)]
struct PyCollection {
    inner: Collection,
}

#[pymethods]
impl PyCollection {
    #[new]
    #[pyo3(signature = (scores, items, is_sorted=false))]
    fn py_new(scores: Vec<f64>, items: Vec<usize>, is_sorted: bool) -> PyResult<Self> {
        if scores.len() != items.len() {
            return Err(PyValueError::new_err(format!(
                "scores and items must have the same length, got {} and {}",
                scores.len(),
                items.len()
            )));
        }
        if scores.iter().any(|score| score.is_nan()) {
            return Err(PyValueError::new_err("scores must not contain NaN"));
        }
        let inner = Collection::new(&scores, &items, is_sorted);
        Ok(PyCollection { inner })
    }

    /// Score of each item, aligned with `items`.
    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.scores())
    }

    /// Item indices.
    #[getter]
    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.items())
    }

    /// Whether the item order is fixed.
    #[getter]
    fn is_sorted(&self) -> bool {
        self.inner.is_sorted()
    }

    /// Convert the collection to a dictionary of built-in types.
    ///
    /// Returns:
    ///     dict[str, Any]: Dictionary with keys `scores`, `items` and `is_sorted`.
    ///
    /// Examples:
    ///     >>> Collection(scores=[0.5, 0.1], items=[1, 4]).to_dict()
    ///     {'scores': [0.5, 0.1], 'items': [1, 4], 'is_sorted': False}
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("scores", self.inner.scores())?;
        dict.set_item("items", self.inner.items())?;
        dict.set_item("is_sorted", self.inner.is_sorted())?;
        Ok(dict)
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let scores = self.scores(py)?.repr()?;
        let items = self.items(py)?.repr()?;
        let is_sorted = if self.is_sorted() { "True" } else { "False" };
        Ok(format!(
            "Collection(scores={scores}, items={items}, is_sorted={is_sorted})"
        ))
    }

    /// Support pickling and copying.
    fn __getnewargs__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyTuple>, bool)> {
        Ok((self.scores(py)?, self.items(py)?, self.is_sorted()))
    }
}

/// Recommend a full page of rows from scored collections.
///
/// Rows are selected by beam search (greedily by default) and each collection is
/// used at most once. Items already shown on the page are penalized to reduce
/// repetition.
///
/// Args:
///     collections (list[Collection]): Candidate collections.
///     position_mask (list[float]): Weight of each column position. Its length
///         is the maximum number of items in a row.
///     num_rows (int): Maximum number of rows to recommend.
///     temp_penalty (float): Number the score of an item is divided by for each unit
///         of its temperature, which rises by its `position_mask` weight when shown.
///         Higher values penalize repetition more. Use 1.0 to disable.
///     cooling_factor (float): Factor by which item temperatures are multiplied
///         after each row. Lower values make the penalty fade faster.
///     beam_width (int): Number of best partial pages kept after each row. Use 1
///         for greedy selection. Higher values are slower but usually find a page
///         with a higher score.
///
/// Returns:
///     RecommendedPage: Recommended page containing ordered rows.
///
/// Raises:
///     ValueError: If `beam_width` is zero or `temp_penalty` is not a finite number
///         of at least 1.
///
/// Examples:
///     >>> collections = [
///     ...     Collection([0.5, 0.1], [1, 4]),
///     ...     Collection([0.3, 0.2], [0, 2], is_sorted=True),
///     ... ]
///     >>> recommend(collections, position_mask=[0.8, 0.2], num_rows=1)
///     RecommendedPage(
///         rows=(
///             RecommendedRow(collection_index=0, items=(1, 4)),
///         ),
///         score=0.42,
///     )
#[pyfunction]
#[pyo3(signature = (collections, position_mask, num_rows, *, temp_penalty=10.0, cooling_factor=0.85, beam_width=1))]
fn recommend(
    py: Python<'_>,
    collections: Vec<PyRef<PyCollection>>,
    position_mask: Vec<f64>,
    num_rows: usize,
    temp_penalty: f64,
    cooling_factor: f64,
    beam_width: usize,
) -> PyResult<RecommendedPage> {
    if beam_width == 0 {
        return Err(PyValueError::new_err("beam_width must be at least 1"));
    }
    check_temp_penalty(temp_penalty)?;
    // TODO: do it without cloning Collection
    let collections: Vec<Collection> = collections.iter().map(|c| (c.inner).clone()).collect();
    let (rows, score) = py.detach(|| {
        let mut state = RecommenderState::new(&collections, position_mask);
        if beam_width == 1 {
            state.recommend_page(num_rows, temp_penalty, cooling_factor)
        } else {
            state.recommend_page_beam(num_rows, temp_penalty, cooling_factor, beam_width)
        }
    });
    into_recommended_page(py, rows, score)
}

pub struct RecommenderConfig {
    pub position_mask: Vec<f64>,
    pub num_rows: usize,
    pub temp_penalty: f64,
    pub cooling_factor: f64,
}

pub struct EaseFPR {
    ranker: EaseRanker,
    collections: Vec<CollectionDefinition>,
    config: RecommenderConfig,
}

impl EaseFPR {
    pub fn new(
        ease_mat: Vec<Vec<f64>>,
        items_in_collections: Vec<Vec<usize>>,
        config: RecommenderConfig,
        item_affinities: Option<Vec<Vec<f64>>>,
        collection_scores: Option<Vec<f64>>,
    ) -> Self {
        let collections = items_in_collections
            .iter()
            .enumerate()
            .map(|(i, items)| {
                let affs = item_affinities.as_ref().map(|a| a[i].as_slice());
                let coll_score = collection_scores.as_ref().map_or(1.0, |s| s[i]);
                CollectionDefinition::with_weights(items, affs, coll_score, false)
            })
            .collect();
        Self::from_collections(ease_mat, collections, config)
    }

    fn from_collections(
        ease_mat: Vec<Vec<f64>>,
        collections: Vec<CollectionDefinition>,
        config: RecommenderConfig,
    ) -> Self {
        let ranker = EaseRanker::new(ease_mat);
        Self {
            ranker,
            collections,
            config,
        }
    }

    pub fn recommend(&self, history: &[usize]) -> (Vec<(usize, Vec<usize>)>, f64) {
        self.ranker.recommend_page(
            history,
            &self.collections,
            &self.config.position_mask,
            self.config.num_rows,
            self.config.temp_penalty,
            self.config.cooling_factor,
        )
    }
}

/// Full-page recommender scoring items with an EASE item-item matrix.
///
/// Args:
///     ease_mat (np.ndarray | list[list[float]]): Square item-item weight matrix,
///         with rows for history items and columns for scored items.
///     items_in_collections (list[list[int]]): Item indices of each collection.
///     position_mask (list[float]): Weight of each column position. Its length
///         is the maximum number of items in a row.
///     num_rows (int): Maximum number of rows to recommend.
///     temp_penalty (float): Number the score of an item is divided by for each unit
///         of its temperature, which rises by its `position_mask` weight when shown.
///         Higher values penalize repetition more. Use 1.0 to disable.
///     cooling_factor (float): Factor by which item temperatures are multiplied
///         after each row. Lower values make the penalty fade faster.
///     item_affinities (list[list[float]] | None): Optional per-item affinity weights
///         in `(0, 1]` matching the shape of `items_in_collections`. Each item's
///         personalization score is multiplied by its affinity within the collection.
///     collection_scores (list[float] | None): Optional positive per-collection
///         multipliers matching the length of `items_in_collections`.
///
/// Raises:
///     ValueError: If `temp_penalty` is not a finite number of at least 1, or if
///         `item_affinities` or `collection_scores` have invalid shapes or values.
///
/// Examples:
///     >>> fpr = EaseRecommender(
///     ...     ease_mat=[[0.0, 0.9], [0.9, 0.0]],
///     ...     items_in_collections=[[0, 1]],
///     ...     position_mask=[0.8, 0.2],
///     ...     num_rows=1,
///     ...     temp_penalty=10.0,
///     ...     cooling_factor=0.85,
///     ... )
#[pyclass(name = "EaseRecommender", module = "full_page_recommender", frozen)]
struct PyEaseFPR {
    inner: Arc<EaseFPR>,
}

#[pymethods]
impl PyEaseFPR {
    #[new]
    #[pyo3(signature = (ease_mat, items_in_collections, position_mask, *, num_rows, temp_penalty, cooling_factor, item_affinities=None, collection_scores=None))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        ease_mat: Vec<Vec<f64>>,
        items_in_collections: Vec<Vec<usize>>,
        position_mask: Vec<f64>,
        num_rows: usize,
        temp_penalty: f64,
        cooling_factor: f64,
        item_affinities: Option<Vec<Vec<f64>>>,
        collection_scores: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        check_temp_penalty(temp_penalty)?;
        let collections = build_collection_definitions(
            &items_in_collections,
            item_affinities.as_deref(),
            collection_scores.as_deref(),
        )?;
        let config = RecommenderConfig {
            position_mask,
            num_rows,
            temp_penalty,
            cooling_factor,
        };
        let inner = EaseFPR::from_collections(ease_mat, collections, config);
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Recommend a page for a user based on their item history.
    ///
    /// Args:
    ///     history (list[int]): Indices of items the user interacted with. These
    ///         items receive a very low score.
    ///
    /// Returns:
    ///     RecommendedPage: Recommended page containing ordered rows.
    ///
    /// Examples:
    ///     >>> fpr = EaseRecommender(
    ///     ...     ease_mat=[
    ///     ...         [0.0, 0.2, 0.9, 0.1],
    ///     ...         [0.2, 0.0, 0.2, 0.1],
    ///     ...         [0.3, 0.2, 0.0, 0.1],
    ///     ...         [0.1, 0.2, 0.3, 0.0],
    ///     ...     ],
    ///     ...     items_in_collections=[[0, 1], [1, 2], [1, 3], [2, 3]],
    ///     ...     position_mask=[0.8, 0.2],
    ///     ...     num_rows=2,
    ///     ...     temp_penalty=1.0,
    ///     ...     cooling_factor=1.0,
    ///     ... )
    ///     >>> fpr.recommend(history=[0])
    ///     RecommendedPage(
    ///         rows=(
    ///             RecommendedRow(collection_index=1, items=(2, 1)),
    ///             RecommendedRow(collection_index=3, items=(2, 3)),
    ///         ),
    ///         score=1.13,
    ///     )
    fn recommend(&self, py: Python<'_>, history: Vec<usize>) -> PyResult<RecommendedPage> {
        let (rows, score) = py.detach(|| self.inner.recommend(&history));
        into_recommended_page(py, rows, score)
    }
}

pub struct TwoTowerFPR {
    ranker: TwoTowerRanker,
    collections: Vec<CollectionDefinition>,
    config: RecommenderConfig,
}

impl TwoTowerFPR {
    pub fn new(
        embeddings: Vec<Vec<f64>>,
        items_in_collections: Vec<Vec<usize>>,
        config: RecommenderConfig,
        item_affinities: Option<Vec<Vec<f64>>>,
        collection_scores: Option<Vec<f64>>,
    ) -> Self {
        let collections = items_in_collections
            .iter()
            .enumerate()
            .map(|(i, items)| {
                let affs = item_affinities.as_ref().map(|a| a[i].as_slice());
                let coll_score = collection_scores.as_ref().map_or(1.0, |s| s[i]);
                CollectionDefinition::with_weights(items, affs, coll_score, false)
            })
            .collect();
        Self::from_collections(embeddings, collections, config)
    }

    fn from_collections(
        embeddings: Vec<Vec<f64>>,
        collections: Vec<CollectionDefinition>,
        config: RecommenderConfig,
    ) -> Self {
        let ranker = TwoTowerRanker::new(embeddings);
        Self {
            ranker,
            collections,
            config,
        }
    }

    pub fn recommend(&self, user_embedding: &[f64]) -> (Vec<(usize, Vec<usize>)>, f64) {
        self.ranker.recommend_page(
            user_embedding,
            &self.collections,
            &self.config.position_mask,
            self.config.num_rows,
            self.config.temp_penalty,
            self.config.cooling_factor,
        )
    }
}

/// Full-page recommender scoring items by user-item embedding dot products.
///
/// Args:
///     embeddings (np.ndarray | list[list[float]]): Embedding of each item.
///     items_in_collections (list[list[int]]): Item indices of each collection.
///     position_mask (list[float]): Weight of each column position. Its length
///         is the maximum number of items in a row.
///     num_rows (int): Maximum number of rows to recommend.
///     temp_penalty (float): Number the score of an item is divided by for each unit
///         of its temperature, which rises by its `position_mask` weight when shown.
///         Higher values penalize repetition more. Use 1.0 to disable.
///     cooling_factor (float): Factor by which item temperatures are multiplied
///         after each row. Lower values make the penalty fade faster.
///     item_affinities (list[list[float]] | None): Optional per-item affinity weights
///         in `(0, 1]` matching the shape of `items_in_collections`. Each item's
///         personalization score is multiplied by its affinity within the collection.
///     collection_scores (list[float] | None): Optional positive per-collection
///         multipliers matching the length of `items_in_collections`.
///
/// Raises:
///     ValueError: If `temp_penalty` is not a finite number of at least 1, or if
///         `item_affinities` or `collection_scores` have invalid shapes or values.
///
/// Examples:
///     >>> fpr = TwoTowerRecommender(
///     ...     embeddings=[[0.1, 0.1], [0.5, 0.2]],
///     ...     items_in_collections=[[0, 1]],
///     ...     position_mask=[0.8, 0.2],
///     ...     num_rows=1,
///     ...     temp_penalty=10.0,
///     ...     cooling_factor=0.85,
///     ... )
#[pyclass(name = "TwoTowerRecommender", module = "full_page_recommender", frozen)]
struct PyTwoTowerFPR {
    inner: Arc<TwoTowerFPR>,
}

#[pymethods]
impl PyTwoTowerFPR {
    #[new]
    #[pyo3(signature = (embeddings, items_in_collections, position_mask, *, num_rows, temp_penalty, cooling_factor, item_affinities=None, collection_scores=None))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        embeddings: Vec<Vec<f64>>,
        items_in_collections: Vec<Vec<usize>>,
        position_mask: Vec<f64>,
        num_rows: usize,
        temp_penalty: f64,
        cooling_factor: f64,
        item_affinities: Option<Vec<Vec<f64>>>,
        collection_scores: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        check_temp_penalty(temp_penalty)?;
        let collections = build_collection_definitions(
            &items_in_collections,
            item_affinities.as_deref(),
            collection_scores.as_deref(),
        )?;
        let config = RecommenderConfig {
            position_mask,
            num_rows,
            temp_penalty,
            cooling_factor,
        };
        let inner = TwoTowerFPR::from_collections(embeddings, collections, config);
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Recommend a page for a user based on their embedding.
    ///
    /// Args:
    ///     user_embedding (list[float]): User embedding with the same dimension as
    ///         the item embeddings.
    ///
    /// Returns:
    ///     RecommendedPage: Recommended page containing ordered rows.
    ///
    /// Examples:
    ///     >>> fpr = TwoTowerRecommender(
    ///     ...     embeddings=[[0.1, 0.1], [0.5, 0.2], [0.9, 0.5], [0.2, 0.1]],
    ///     ...     items_in_collections=[[0, 1], [1, 2], [1, 3], [2, 3]],
    ///     ...     position_mask=[0.8, 0.2],
    ///     ...     num_rows=2,
    ///     ...     temp_penalty=1.0,
    ///     ...     cooling_factor=1.0,
    ///     ... )
    ///     >>> fpr.recommend(user_embedding=[1.0, 1.0])
    ///     RecommendedPage(
    ///         rows=(
    ///             RecommendedRow(collection_index=1, items=(2, 1)),
    ///             RecommendedRow(collection_index=3, items=(2, 3)),
    ///         ),
    ///         score=1.85,
    ///     )
    fn recommend(&self, py: Python<'_>, user_embedding: Vec<f64>) -> PyResult<RecommendedPage> {
        let (rows, score) = py.detach(|| self.inner.recommend(&user_embedding));
        into_recommended_page(py, rows, score)
    }
}

/// Full-page recommendations: select and order collections and their items.
#[pymodule]
mod full_page_recommender {
    #[pymodule_export]
    use super::{PyCollection, PyEaseFPR, PyTwoTowerFPR, RecommendedPage, RecommendedRow};

    #[pymodule_export]
    use super::recommend;
}
