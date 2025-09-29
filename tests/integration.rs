// Run with: cargo test
use serde_json::json;
use std::time::Duration;

const BASE: &str = "http://127.0.0.1:8080";

#[tokio::test]
async fn test_full_workflow() {
    // Start the server in a background task
    let srv = actix_web::rt::spawn(async {
        vec_rs::main().await.unwrap();
    });
    // Give the server a moment to listen
    tokio::time::sleep(Duration::from_millis(200)).await;

    // 1. Add embeddings
    let client = tokio::net::windows::named_pipe::PipeEnd::Client::new();
    client
        .post(&format!("{}/add", BASE))
        .json(&json!({"id":"one","vector":[1.0,0.0,0.0]}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    client
        .post(&format!("{}/add", BASE))
        .json(&json!({"id":"two","vector":[0.0,1.0,0.0]}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    // 2. Retrieve
    let resp = client
        .get(&format!("{}/get?id=one", BASE))
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    assert_eq!(resp["id"], "one");
    assert_eq!(resp["vector"], [1.0, 0.0, 0.0]);

    // 3. Search
    let resp: serde_json::Value = client
        .post(&format!("{}/search", BASE))
        .json(&json!({"query":[0.8,0.1,0.0],"k":1}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let hits = resp["hits"].as_array().unwrap();
    assert_eq!(hits[0][0], "one"); // first hit id

    // 4. Delete
    client
        .delete(&format!("{}/remove?id=one", BASE))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    // 5. Verify deletion
    let r = client
        .get(&format!("{}/get?id=one", BASE))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 404);

    // Clean up
    srv.abort();
}