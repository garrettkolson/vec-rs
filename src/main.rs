use actix_web::App;
use embedding_web::server::*;

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    // Initialise shared store
    let store = Data::new(embedding_web::SharedStore::default());

    println!("🌀  Embedding web server listening on http://0.0.0.0:8080");

    actix_web::HttpServer::new(move || {
        App::new()
            .app_data(store.clone())
            .service(add)
            .service(get)
            .service(remove)
            .service(search)
    })
    .bind(("0.0.0.0", 8080))?
    .run()
    .await
}