use tonic::transport::Server;
use tokio::sync::mpsc;
use tracing::{info, warn, error};
use metrics_exporter_prometheus::PrometheusBuilder;

pub mod proxy;
pub mod inference {
    tonic::include_proto!("inference");
}

use inference::inference_service_server::InferenceServiceServer;
use inference::inference_service_client::InferenceServiceClient;
use proxy::server::MyInferenceProxy;
use proxy::batcher::run_batcher;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {

    tracing_subscriber::fmt::init();

    PrometheusBuilder::new()
        .with_http_listener(([0, 0, 0, 0], 9090))
        .install()
        .expect("failed to install Prometheus recorder");
    
    info!("Metrics server running on http://localhost:9090/metrics");

    // Read from environment variable, fallback to localhost for local dev
    let addr = std::env::var("PROXY_LISTEN_ADDR")
        .unwrap_or_else(|_| "[::1]:50051".to_string())
        .parse()?;

    info!("Attempting to connect to worker nodes...");

    // Read worker addresses from env var (comma-separated), fallback for local dev
    let worker_addrs_str = std::env::var("WORKER_ADDRESSES")
        .unwrap_or_else(|_| "http://[::1]:50052,http://[::1]:50053,http://[::1]:50054".to_string());
    
    let worker_addrs: Vec<&str> = worker_addrs_str.split(',').collect();
    let mut worker_clients = Vec::new();

    for addr_str in worker_addrs {
        let addr_str = addr_str.trim();
        match InferenceServiceClient::connect(addr_str.to_string()).await {
            Ok(client) => {
                info!("Connected to worker node at {}", addr_str);
                worker_clients.push(client);
            }
            Err(e) => {
                warn!("Failed to connect to worker at {}: {}", addr_str, e);
            }
        }
    }

    // safety check: if all workers are offline, crash the proxy
    if worker_clients.is_empty() {
        error!("FATAL: No worker nodes are available. Exiting...");
        panic!("No workers online");
    }
    // initialize mpsc channel for batching
    let (tx, rx) = mpsc::channel(100);

    tokio::spawn(async move {
        run_batcher(rx, worker_clients).await;
    });

    let proxy = MyInferenceProxy::new(tx);

    info!("Inference Proxy listening on {}", addr);

    Server::builder()
        .add_service(InferenceServiceServer::new(proxy))
        .serve(addr)
        .await?;
    
    Ok(())
}
