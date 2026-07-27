use tokio::sync::mpsc;
use std::time::Duration;
use tracing::info;
use metrics::histogram;
use tonic::transport::Channel;

use super::BatchRequest;
use crate::inference::PredictRequest;
use crate::inference::inference_service_client::InferenceServiceClient;

// background task that aggregates and processes requests
pub async fn run_batcher(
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