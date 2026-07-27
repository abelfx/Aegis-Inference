use tonic::{Request, Response, Status, transport::Server};
use tokio::sync::{mpsc, oneshot};
use std::time::{Duration, Instant};
use tonic::transport::Channel;

use tracing::{info};
use metrics::{counter, histogram};
use metrics_exporter_prometheus::PrometheusBuilder;

pub mod inference {
    tonic::include_proto!("inference");
}

use inference::inference_service_server::{InferenceService, InferenceServiceServer};
use inference::{PredictRequest, PredictResponse};
use inference::inference_service_client::InferenceServiceClient;

struct BatchRequest {
    tensor_data: Vec<f32>,
    response_channel: oneshot::Sender<Vec<f32>>,
}

#[derive(Clone)]
pub struct MyInferenceProxy {
    // channel to send batch requests to the batcher
    request_tx: mpsc::Sender<BatchRequest>,
}

#[tonic::async_trait]
impl InferenceService for MyInferenceProxy {
    // function called when a client calls the "Predict" endpoint
    async fn predict(
        &self,
        request: Request<PredictRequest>,
    ) -> Result<Response<PredictResponse>, Status> {
        
        info!("Received a request from a client.");

        counter!("proxy_requests_total").increment(1);

        let start_time = Instant::now();

        // extract struct from wrapper
        let req_data = request.into_inner();
        let (tx, rx) = oneshot::channel();

        let batch_req = BatchRequest {
            tensor_data: req_data.tensor_data,
            response_channel: tx,
        };

        self.request_tx.send(batch_req).await.unwrap();

        // wait for the response from the batcher
        let result_data = rx.await.unwrap();

        let duration = start_time.elapsed().as_secs_f64();
        histogram!("proxy_request_duration_seconds").record(duration);
        info!("Request processed in {:.3} seconds.", duration);

        // generate a response 
        let response = PredictResponse {
            tensor_data: result_data,
        };

        Ok(Response::new(response))

    }
}

// background task that aggregates and processes requests
async fn run_batcher(
    mut request_rx: mpsc::Receiver<BatchRequest>,
    mut worker_clients: Vec<InferenceServiceClient<Channel>>
) {
    let mut current_batch = Vec::new();
    let mut response_channels = Vec::new();
    let mut input_sizes = Vec::new();

    let mut next_worker_index = 0;

    info!("Batch process ready, Connected to {} workers.", worker_clients.len());
    
    loop {
        // enforce a max latency of 3 sec per batch window
        let timeout_result = tokio::time::timeout(Duration::from_secs(3), request_rx.recv()).await;

        let is_timeout = timeout_result.is_err();

        match timeout_result {
            Ok(Some(req)) => {
                // aggregate incomign request data
                input_sizes.push(req.tensor_data.len());
                current_batch.extend(req.tensor_data);
                response_channels.push(req.response_channel);
            }
            Ok(None) => break, // channel closed
            Err(_) => {
                // timeout reached, process the current batch
                if response_channels.is_empty() {
                    continue;
                }
            }
        }

        // process the batch (dummy processing here)
        if response_channels.len() >= 2 || is_timeout {
            // Round Robin Algorithm
            let worker_idx = next_worker_index;

            info!("Dispatching batch of {} items to worker node #{}", response_channels.len(), worker_idx + 1);
            histogram!("proxy_batch_size").record(current_batch.len() as f64);

            let request = tonic::Request::new(PredictRequest {
                tensor_data: current_batch.clone(),
            });

            let worker_client = &mut worker_clients[worker_idx];

            let worker_response = worker_client.predict(request).await.unwrap();
            let processed_batch = worker_response.into_inner().tensor_data;

            next_worker_index = (next_worker_index + 1) % worker_clients.len();

            // split resulting tensor back into original sizes and dispatch
            let mut start_index = 0;
            for (channel, size) in response_channels.into_iter().zip(input_sizes.into_iter()) {
                let client_result = processed_batch[start_index..start_index + size].to_vec();
                let _ = channel.send(client_result);
                start_index += size;
            }

            // reset for the next batch
            current_batch.clear();
            input_sizes = Vec::new();
            response_channels = Vec::new();
        }
    }


}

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

    let proxy = MyInferenceProxy {
        request_tx: tx,
    };

    info!("Inference Proxy listening on {}", addr);

    Server::builder()
        .add_service(InferenceServiceServer::new(proxy))
        .serve(addr)
        .await?;
    
    Ok(())
}
