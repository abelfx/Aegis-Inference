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

    let addr = "[::1]:50051".parse()?;

    info!("Attempting to connect to worker nodes...");

    let worker_ports = vec!["50052", "50053", "50054"];
    let mut worker_clients = Vec::new();

    for port in worker_ports {
        let worker_addr = format!("http://[::1]:{}", port);
        match InferenceServiceClient::connect(worker_addr).await {
            Ok(client) => {
                info!("Connected to worker node on port {}", port);
                worker_clients.push(client);
            }
            Err(e) => {
                info!("Failed to connect to worker node on port {}: {}", port, e);
            }
        }
    }

    // safety check: if all workers are offline, crash the proxy
    if worker_clients.is_empty() {
        panic!("FATAL: No worker nodes are available. Exiting...");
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
