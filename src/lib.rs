use crate::collection::Collection;
use crate::models::ease::EaseRanker;
use crate::models::two_tower::TwoTowerRanker;
use crate::ranker::{CollectionDefinition, Ranker};
use crate::recommender_state::RecommenderState;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

mod collection;
pub mod models;
pub mod ranker;
mod recommender_state;

fn into_recommended_page(
    py: Python<'_>,
    rows: Vec<(usize, Vec<usize>)>,
    score: f64,
) -> PyResult<Py<PyAny>> {
    let models = py.import("full_page_recommender.models")?;
    let row_construct = models
        .getattr("RecommendedRow")?
        .getattr("model_construct")?;
    let page_construct = models
        .getattr("RecommendedPage")?
        .getattr("model_construct")?;

    let py_rows: Vec<Py<PyAny>> = rows
        .into_iter()
        .map(|(collection_index, items)| {
            let kwargs = PyDict::new(py);
            kwargs.set_item("collection_index", collection_index)?;
            kwargs.set_item("items", items)?;
            row_construct.call((), Some(&kwargs)).map(Bound::unbind)
        })
        .collect::<PyResult<_>>()?;

    let page_kwargs = PyDict::new(py);
    page_kwargs.set_item("rows", py_rows)?;
    page_kwargs.set_item("score", score)?;
    page_construct
        .call((), Some(&page_kwargs))
        .map(Bound::unbind)
}

/// A collection of scored items that can be recommended as a single row.
///
/// Args:
///     scores (list[float]): Score of each item, aligned with `items`.
///     items (list[int]): Non-negative item indices.
///     is_sorted (bool): Whether the item order is fixed. If false, items are
///         ordered by their score when recommended.
///
/// Examples:
///     >>> collection = PyCollection(scores=[0.5, 0.1], items=[1, 4])
#[pyclass(module = "full_page_recommender")]
struct PyCollection {
    inner: Collection,
}

#[pymethods]
impl PyCollection {
    #[new]
    #[pyo3(signature = (scores, items, is_sorted=false))]
    fn py_new(scores: Vec<f64>, items: Vec<usize>, is_sorted: bool) -> Self {
        let inner = Collection::new(&scores, &items, is_sorted);
        PyCollection { inner }
    }
}

/// Recommend a full page of rows from scored collections.
///
/// Rows are selected by beam search (greedily by default) and each collection is
/// used at most once. Items already shown on the page are penalized to reduce
/// repetition.
///
/// Args:
///     collections (list[PyCollection]): Candidate collections.
///     position_mask (list[float]): Weight of each column position. Its length
///         is the maximum number of items in a row.
///     num_rows (int): Maximum number of rows to recommend.
///     temp_penalty (float): Factor applied to the score of an item for each unit
///         of its temperature, which rises by its `position_mask` weight when shown.
///         Use 1.0 to disable.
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
///     ValueError: If `beam_width` is zero.
///
/// Examples:
///     >>> collections = [
///     ...     PyCollection([0.5, 0.1], [1, 4]),
///     ...     PyCollection([0.3, 0.2], [0, 2], is_sorted=True),
///     ... ]
///     >>> recommend(collections, position_mask=[0.8, 0.2], num_rows=1)
///     RecommendedPage(
///         rows=[
///             RecommendedRow(collection_index=0, items=[1, 4]),
///         ],
///         score=0.42,
///     )
#[pyfunction]
#[pyo3(signature = (collections, position_mask, num_rows, *, temp_penalty=0.1, cooling_factor=0.85, beam_width=1))]
fn recommend(
    py: Python<'_>,
    collections: Vec<PyRef<PyCollection>>,
    position_mask: Vec<f64>,
    num_rows: usize,
    temp_penalty: f64,
    cooling_factor: f64,
    beam_width: usize,
) -> PyResult<Py<PyAny>> {
    if beam_width == 0 {
        return Err(PyValueError::new_err("beam_width must be at least 1"));
    }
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

pub struct EaseFPR {
    ranker: EaseRanker,
    collections: Vec<CollectionDefinition>,
    position_mask: Vec<f64>,
    num_rows: usize,
    temp_penalty: f64,
    cooling_factor: f64,
}

impl EaseFPR {
    pub fn new(
        ease_mat: Vec<Vec<f64>>,
        items_in_collections: Vec<Vec<usize>>,
        position_mask: Vec<f64>,
        num_rows: usize,
        temp_penalty: f64,
        cooling_factor: f64,
    ) -> Self {
        let ranker = EaseRanker::new(ease_mat);
        let collections = items_in_collections
            .iter()
            .map(|items| CollectionDefinition::new(items, false))
            .collect();
        Self {
            ranker,
            collections,
            position_mask,
            num_rows,
            temp_penalty,
            cooling_factor,
        }
    }

    pub fn recommend(&self, history: &[usize]) -> (Vec<(usize, Vec<usize>)>, f64) {
        self.ranker.recommend_page(
            history,
            &self.collections,
            &self.position_mask,
            self.num_rows,
            self.temp_penalty,
            self.cooling_factor,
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
///     temp_penalty (float): Factor applied to the score of an item for each unit
///         of its temperature, which rises by its `position_mask` weight when shown.
///         Use 1.0 to disable.
///     cooling_factor (float): Factor by which item temperatures are multiplied
///         after each row. Lower values make the penalty fade faster.
///
/// Examples:
///     >>> fpr = PyEaseFPR(
///     ...     ease_mat=[[0.0, 0.9], [0.9, 0.0]],
///     ...     items_in_collections=[[0, 1]],
///     ...     position_mask=[0.8, 0.2],
///     ...     num_rows=1,
///     ...     temp_penalty=0.1,
///     ...     cooling_factor=0.85,
///     ... )
#[pyclass(module = "full_page_recommender")]
struct PyEaseFPR {
    inner: Arc<EaseFPR>,
}

#[pymethods]
impl PyEaseFPR {
    #[new]
    #[pyo3(signature = (ease_mat, items_in_collections, position_mask, *, num_rows, temp_penalty, cooling_factor)
    )]
    fn py_new(
        ease_mat: Vec<Vec<f64>>,
        items_in_collections: Vec<Vec<usize>>,
        position_mask: Vec<f64>,
        num_rows: usize,
        temp_penalty: f64,
        cooling_factor: f64,
    ) -> Self {
        let inner = EaseFPR::new(
            ease_mat,
            items_in_collections,
            position_mask,
            num_rows,
            temp_penalty,
            cooling_factor,
        );
        Self {
            inner: Arc::new(inner),
        }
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
    ///     >>> fpr = PyEaseFPR(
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
    ///         rows=[
    ///             RecommendedRow(collection_index=1, items=[2, 1]),
    ///             RecommendedRow(collection_index=3, items=[2, 3]),
    ///         ],
    ///         score=1.13,
    ///     )
    fn recommend(&self, py: Python<'_>, history: Vec<usize>) -> PyResult<Py<PyAny>> {
        let (rows, score) = py.detach(|| self.inner.recommend(&history));
        into_recommended_page(py, rows, score)
    }
}

pub struct TwoTowerFPR {
    ranker: TwoTowerRanker,
    collections: Vec<CollectionDefinition>,
    position_mask: Vec<f64>,
    num_rows: usize,
    temp_penalty: f64,
    cooling_factor: f64,
}

impl TwoTowerFPR {
    pub fn new(
        embeddings: Vec<Vec<f64>>,
        items_in_collections: Vec<Vec<usize>>,
        position_mask: Vec<f64>,
        num_rows: usize,
        temp_penalty: f64,
        cooling_factor: f64,
    ) -> Self {
        let ranker = TwoTowerRanker::new(embeddings);
        let collections = items_in_collections
            .iter()
            .map(|items| CollectionDefinition::new(items, false))
            .collect();
        Self {
            ranker,
            collections,
            position_mask,
            num_rows,
            temp_penalty,
            cooling_factor,
        }
    }

    pub fn recommend(&self, user_embedding: &[f64]) -> (Vec<(usize, Vec<usize>)>, f64) {
        self.ranker.recommend_page(
            user_embedding,
            &self.collections,
            &self.position_mask,
            self.num_rows,
            self.temp_penalty,
            self.cooling_factor,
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
///     temp_penalty (float): Factor applied to the score of an item for each unit
///         of its temperature, which rises by its `position_mask` weight when shown.
///         Use 1.0 to disable.
///     cooling_factor (float): Factor by which item temperatures are multiplied
///         after each row. Lower values make the penalty fade faster.
///
/// Examples:
///     >>> fpr = PyTwoTowerFPR(
///     ...     embeddings=[[0.1, 0.1], [0.5, 0.2]],
///     ...     items_in_collections=[[0, 1]],
///     ...     position_mask=[0.8, 0.2],
///     ...     num_rows=1,
///     ...     temp_penalty=0.1,
///     ...     cooling_factor=0.85,
///     ... )
#[pyclass(module = "full_page_recommender")]
struct PyTwoTowerFPR {
    inner: Arc<TwoTowerFPR>,
}

#[pymethods]
impl PyTwoTowerFPR {
    #[new]
    #[pyo3(signature = (embeddings, items_in_collections, position_mask, *, num_rows, temp_penalty, cooling_factor))]
    fn py_new(
        embeddings: Vec<Vec<f64>>,
        items_in_collections: Vec<Vec<usize>>,
        position_mask: Vec<f64>,
        num_rows: usize,
        temp_penalty: f64,
        cooling_factor: f64,
    ) -> Self {
        let inner = TwoTowerFPR::new(
            embeddings,
            items_in_collections,
            position_mask,
            num_rows,
            temp_penalty,
            cooling_factor,
        );
        Self {
            inner: Arc::new(inner),
        }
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
    ///     >>> fpr = PyTwoTowerFPR(
    ///     ...     embeddings=[[0.1, 0.1], [0.5, 0.2], [0.9, 0.5], [0.2, 0.1]],
    ///     ...     items_in_collections=[[0, 1], [1, 2], [1, 3], [2, 3]],
    ///     ...     position_mask=[0.8, 0.2],
    ///     ...     num_rows=2,
    ///     ...     temp_penalty=1.0,
    ///     ...     cooling_factor=1.0,
    ///     ... )
    ///     >>> fpr.recommend(user_embedding=[1.0, 1.0])
    ///     RecommendedPage(
    ///         rows=[
    ///             RecommendedRow(collection_index=1, items=[2, 1]),
    ///             RecommendedRow(collection_index=3, items=[2, 3]),
    ///         ],
    ///         score=1.85,
    ///     )
    fn recommend(&self, py: Python<'_>, user_embedding: Vec<f64>) -> PyResult<Py<PyAny>> {
        let (rows, score) = py.detach(|| self.inner.recommend(&user_embedding));
        into_recommended_page(py, rows, score)
    }
}

/// Full-page recommendations: select and order collections and their items.
#[pymodule]
mod full_page_recommender {
    #[pymodule_export]
    use super::{PyCollection, PyEaseFPR, PyTwoTowerFPR};

    #[pymodule_export]
    use super::recommend;
}
