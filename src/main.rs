use metrics_exporter_prometheus::PrometheusBuilder;
use tokio::sync::mpsc;
use tonic::transport::Server;
use tracing::{error, info, warn};

pub mod proxy;
pub mod inference {
    tonic::include_proto!("inference");
}

use inference::inference_service_client::InferenceServiceClient;
use inference::inference_service_server::InferenceServiceServer;
use proxy::batcher::run_batcher;
use proxy::server::MyInferenceProxy;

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

    let worker_addrs: Vec<&str> = worker_addrs_str
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();

    let mut worker_clients = Vec::new();

    for addr_str in worker_addrs {
        let mut attempts = 0;
        loop {
            match InferenceServiceClient::connect(addr_str.to_string()).await {
                Ok(client) => {
                    info!("Connected to worker node at {}", addr_str);
                    worker_clients.push(client);
                    break;
                }
                Err(e) => {
                    attempts += 1;
                    if attempts >= 5 {
                        warn!("Gave up connecting to worker at {}: {}", addr_str, e);
                        break;
                    }
                    warn!(
                        "Worker {} not ready yet. Retrying in 2 seconds...",
                        addr_str
                    );
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                }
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

    let proxy_workers = worker_clients.clone();
    tokio::spawn(async move {
        run_batcher(rx, worker_clients).await;
    });

    let proxy = MyInferenceProxy::new(tx, proxy_workers);

    info!("Inference Proxy listening on {}", addr);

    Server::builder()
        .add_service(InferenceServiceServer::new(proxy))
        .serve(addr)
        .await?;

    Ok(())
}
