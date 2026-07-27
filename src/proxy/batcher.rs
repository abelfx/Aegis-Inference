use tokio::sync::mpsc;
use std::time::Duration;
use tracing::{info, error};
use metrics::histogram;
use tonic::transport::Channel;

use super::BatchRequest;
use crate::inference::PredictRequest;
use crate::inference::inference_service_client::InferenceServiceClient;

// background task that aggregates and processes requests
pub async fn run_batcher(
    mut request_rx: mpsc::Receiver<BatchRequest>,
    worker_clients: Vec<InferenceServiceClient<Channel>>
) {
    let mut next_worker_index = 0;
    
    info!("Continuous Batch processor ready. Connected to {} workers.", worker_clients.len());
    
    loop {
        // 1. Block until the FIRST request arrives
        let first_req = match request_rx.recv().await {
            Some(req) => req,
            None => break, // Channel closed
        };

        let mut current_requests = vec![first_req];

        // 2. We got a request! Wait a tiny micro-window (50ms) to let other concurrent requests pile up
        tokio::time::sleep(Duration::from_millis(50)).await;

        // 3. Drain everything else that arrived in that 50ms window instantly
        while let Ok(req) = request_rx.try_recv() {
            current_requests.push(req);
            
            // Optional: Cap the batch size to protect the GPU (e.g., max 32 items)
            if current_requests.len() >= 32 {
                break;
            }
        }

        let batch_size = current_requests.len();
        histogram!("proxy_batch_size").record(batch_size as f64);

        // 4. Round-Robin Worker Selection
        let worker_idx = next_worker_index;
        next_worker_index = (next_worker_index + 1) % worker_clients.len();
        
        // Tonic clients are just Arc wrappers around HTTP/2 multiplexers, so cloning them is incredibly cheap!
        let mut worker_client = worker_clients[worker_idx].clone();

        info!("Dispatching batch of {} requests to worker node #{}", batch_size, worker_idx + 1);

        // 5. THE MAGIC: Spawn a background task to handle the network call to the worker!
        // This means the batcher loop instantly goes back to catching new requests!
        tokio::spawn(async move {
            let mut aggregated_tensor = Vec::new();
            let mut input_sizes = Vec::new();
            let mut response_channels = Vec::new();

            for req in current_requests {
                input_sizes.push(req.tensor_data.len());
                aggregated_tensor.extend(req.tensor_data);
                response_channels.push(req.response_channel);
            }

            let request = tonic::Request::new(PredictRequest {
                tensor_data: aggregated_tensor,
            });

            // Send to worker and wait inside this isolated background task
            match worker_client.predict(request).await {
                Ok(worker_response) => {
                    let processed_batch = worker_response.into_inner().tensor_data;
                    
                    let mut start_index = 0;
                    for (channel, size) in response_channels.into_iter().zip(input_sizes.into_iter()) {
                        let client_result = processed_batch[start_index..start_index + size].to_vec();
                        let _ = channel.send(client_result);
                        start_index += size;
                    }
                }
                Err(e) => {
                    error!("Worker failed to process batch: {}", e);
                    // (We will add proper error broadcasting back to clients here in the future)
                }
            }
        });
    }
}