use actix_web::{
    delete, get, post,
    web::{self, Data, Json, Query},
    HttpResponse, Responder,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::{EmbeddingStore, Metric, SharedStore};

/// Convenience type aliases
pub type JsonResult = actix_web::Result<HttpResponse, actix_web::Error>;
pub type StoreData = actix_web::web::Data<EmbeddingStore>;

/// ---------- Request / Response structs ----------

#[derive(Deserialize)]
pub struct AddReq {
    id: String,
    vector: Vec<f32>,
}

#[derive(Serialize)]
pub struct GetResp {
    id: String,
    vector: Vec<f32>,
}

#[derive(Deserialize)]
pub struct RemoveReq {
    id: String,
}

#[derive(Deserialize)]
pub struct SearchReq {
    query: Vec<f32>,
    k: usize,
    metric: Option<Metric>, // if omitted, default to Cosine
}

#[derive(Serialize)]
pub struct SearchResp {
    hits: Vec<(String, f32)>,
}

/// ---------- Handlers ----------

#[post("/add")]
async fn add(req: Json<AddReq>, store: StoreData) -> JsonResult<()> {
    let mut guard = store.0.write().unwrap();
    match guard.add(req.id.clone(), req.vector.clone()) {
        Ok(_) => Ok(HttpResponse::Created().finish()),
        Err(e) => Ok(HttpResponse::BadRequest().body(e.to_string())),
    }
}

#[get("/get")]
async fn get(id: Query<RemoveReq>, store: StoreData) -> JsonResult<GetResp> {
    let guard = store.0.read().unwrap();
    match guard.get(&id.id) {
        Ok(vec) => Ok(HttpResponse::Ok().json(GetResp { id: id.id.clone(), vector: vec })),
        Err(e) => Ok(HttpResponse::NotFound().body(e.to_string())),
    }
}

#[delete("/remove")]
async fn remove(id: Query<RemoveReq>, store: StoreData) -> JsonResult<()> {
    let mut guard = store.0.write().unwrap();
    match guard.remove(&id.id) {
        Ok(_) => Ok(HttpResponse::Ok().finish()),
        Err(e) => Ok(HttpResponse::NotFound().body(e.to_string())),
    }
}

#[post("/search")]
async fn search(req: Json<SearchReq>, store: StoreData) -> JsonResult<SearchResp> {
    let guard = store.0.read().unwrap();
    let metric = req.metric.unwrap_or(Metric::Cosine);
    match guard.knn(&req.query, req.k, metric) {
        Ok(hits) => Ok(HttpResponse::Ok().json(SearchResp { hits })),
        Err(e) => Ok(HttpResponse::BadRequest().body(e.to_string())),
    }
}