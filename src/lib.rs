//! # embedding_store
//!
//! A small embedding store that can be used inside a web service.  
//! It’s internally wrapped in an `Arc<RwLock<_>>` so all handlers can safely share a single instance.  
//! The public API is identical to the earlier example, but all functions take &self (not &mut).

pub mod server;

use std::collections::HashMap;
use std::sync::RwLock;
use std::sync::Arc;
use thiserror::Error;

/// Supported distance metrics
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub enum Metric {
    Cosine,
    Euclidean,
}

/// Error type used by the API
#[derive(Debug, Error)]
pub enum StoreError {
    #[error("vector dimension `{0}` does not match stored dimensions `{1}`")]
    DimMismatch(usize, usize),
    #[error("ID `{0}` already exists")]
    DuplicateID(String),
    #[error("ID `{0}` was not found")]
    NotFound(String),
    #[error("Store is empty")]
    Empty,
}

/// The inner store – not thread‑safe itself
#[derive(Debug, Default)]
pub struct EmbeddingStore {
    data: HashMap<String, Vec<f32>>,
    dim: Option<usize>,
}

impl EmbeddingStore {
    pub fn new() -> Self {
        Self {
            data: HashMap::new(),
            dim: None,
        }
    }

    /// Add a new vector – returns an error if the id already exists or dimension mismatch
    pub fn add(&mut self, id: String, vec: Vec<f32>) -> Result<(), StoreError> {
        // first vector defines dimensionality
        let len = vec.len();
        match self.dim {
            Some(d) if d != len => return Err(StoreError::DimMismatch(len, d)),
            Some(_) => {}
            None => self.dim = Some(len),
        }

        if self.data.contains_key(&id) {
            return Err(StoreError::DuplicateID(id));
        }

        self.data.insert(id, vec);
        Ok(())
    }

    /// Remove a vector – error if id not present
    pub fn remove(&mut self, id: &str) -> Result<(), StoreError> {
        if self.data.remove(id).is_none() {
            return Err(StoreError::NotFound(id.to_string()));
        }
        Ok(())
    }

    /// Get a vector – error if not present
    pub fn get(&self, id: &str) -> Result<Vec<f32>, StoreError> {
        self.data
            .get(id)
            .cloned()
            .ok_or_else(|| StoreError::NotFound(id.to_string()))
    }

    /// Find k‑nearest neighbours
    pub fn knn(
        &self,
        query: &[f32],
        k: usize,
        metric: Metric,
    ) -> Result<Vec<(String, f32)>, StoreError> {
        let dim = self.dim.ok_or(StoreError::Empty)?;
        if query.len() != dim {
            return Err(StoreError::DimMismatch(query.len(), dim));
        }

        let mut distances: Vec<(String, f32)> = Vec::with_capacity(self.data.len());

        for (id, vec) in &self.data {
            let d = match metric {
                Metric::Cosine => Self::cosine_similarity(vec, query),
                Metric::Euclidean => Self::euclidean_distance(vec, query),
            };
            distances.push((id.clone(), d));
        }

        // sort: Cosine – descending, Euclidean – ascending
        match metric {
            Metric::Cosine => distances.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap()),
            Metric::Euclidean => distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap()),
        }

        Ok(distances.into_iter().take(k).collect())
    }

    // --------------------------------------------------------------------------- //
    // Math helpers – identical to the earlier version

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let norm_a = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm_a == 0.0 || norm_b == 0.0 { 0.0 } else { dot / (norm_a * norm_b) }
    }

    fn euclidean_distance(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>().sqrt()
    }

    // --------------------------------------------------------------------------- //
    // Convenience

    pub fn len(&self) -> usize { self.data.len() }
    pub fn is_empty(&self) -> bool { self.data.is_empty() }
}

#[derive(Clone)]
pub struct SharedStore(pub Arc<RwLock<EmbeddingStore>>);

impl Default for SharedStore {
    fn default() -> Self {
        Self(Arc::new(RwLock::new(EmbeddingStore::new())))
    }
}