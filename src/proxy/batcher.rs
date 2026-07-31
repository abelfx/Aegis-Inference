use metrics::histogram;
use std::time::Duration;
use tokio::sync::mpsc;
use tonic::transport::Channel;
use tracing::{error, info};
use shared_memory::*;

use super::BatchRequest;
use crate::inference::PredictRequest;
use crate::inference::inference_service_client::InferenceServiceClient;

// background task that aggregates and processes requests
pub async fn run_batcher(
    mut request_rx: mpsc::Receiver<BatchRequest>,
    worker_clients: Vec<InferenceServiceClient<Channel>>,
) {
    let mut next_worker_index = 0;

    info!(
        "Continuous Batch processor ready. Connected to {} workers.",
        worker_clients.len()
    );

    loop {
        let first_req = match request_rx.recv().await {
            Some(req) => req,
            None => break, // Channel closed
        };
        let mut current_requests = vec![first_req];

        tokio::time::sleep(Duration::from_millis(50)).await;

        while let Ok(req) = request_rx.try_recv() {
            current_requests.push(req);

            // Optional: Cap the batch size to protect the GPU
            if current_requests.len() >= 32 {
                break;
            }
        }

        let batch_size = current_requests.len();
        histogram!("proxy_batch_size").record(batch_size as f64);

        let worker_idx = next_worker_index;
        next_worker_index = (next_worker_index + 1) % worker_clients.len();

        let mut worker_client = worker_clients[worker_idx].clone();

        info!(
            "Dispatching batch of {} requests to worker node #{}",
            batch_size,
            worker_idx + 1
        );

        tokio::spawn(async move {
            let mut aggregated_tensor = Vec::new();
            let mut input_sizes = Vec::new();
            let mut response_channels = Vec::new();

            for req in current_requests {
                input_sizes.push(req.tensor_data.len());
                aggregated_tensor.extend(req.tensor_data);
                response_channels.push(req.response_channel);
            }

            // Zero-Copy Optimization
            let bytes_size = aggregated_tensor.len() * std::mem::size_of::<f32>();
            
            let request = match ShmemConf::new().size(bytes_size).create() {
                Ok(mut shmem) => {
                    shmem.set_owner(false); // We drop it here, but keep the OS block alive
                    let shm_name = shmem.get_os_id().to_string();
                    unsafe {
                        let ptr = shmem.as_ptr() as *mut f32;
                        std::ptr::copy_nonoverlapping(aggregated_tensor.as_ptr(), ptr, aggregated_tensor.len());
                    }
                    tonic::Request::new(PredictRequest {
                        tensor_data: vec![], // Empty payload!
                        shm_name,
                        shm_size: bytes_size as u64,
                    })
                }
                Err(e) => {
                    error!("Failed to create shared memory (fallback to network): {}", e);
                    tonic::Request::new(PredictRequest {
                        tensor_data: aggregated_tensor.clone(),
                        shm_name: "".to_string(),
                        shm_size: 0,
                    })
                }
            };

            // Send to worker and wait inside this isolated background task
            match worker_client.predict(request).await {
                Ok(worker_response) => {
                    let resp = worker_response.into_inner();
                    
                    let processed_batch = if !resp.shm_name.is_empty() {
                        // Re-open shared memory
                        let mut result = vec![0.0; aggregated_tensor.len()];
                        match ShmemConf::new().os_id(&resp.shm_name).open() {
                            Ok(mut shmem) => {
                                shmem.set_owner(true); // Take ownership so it gets deleted on drop
                                unsafe {
                                    let ptr = shmem.as_ptr() as *const f32;
                                    std::ptr::copy_nonoverlapping(ptr, result.as_mut_ptr(), aggregated_tensor.len());
                                }
                            }
                            Err(e) => {
                                error!("Failed to re-open shared memory: {}", e);
                            }
                        }
                        result
                    } else {
                        resp.tensor_data
                    };

                    let mut start_index = 0;
                    for (channel, size) in response_channels.into_iter().zip(input_sizes) {
                        let client_result =
                            processed_batch[start_index..start_index + size].to_vec();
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

#[cfg(test)]
mod tests {

    #[tokio::test]
    async fn test_tensor_aggregation_logic() {
        let input_tensors = vec![vec![1.0, 2.0], vec![3.0, 4.0, 5.0], vec![6.0]];

        let mut aggregated_tensor = Vec::new();
        let mut input_sizes = Vec::new();

        for tensor in input_tensors {
            input_sizes.push(tensor.len());
            aggregated_tensor.extend(tensor);
        }

        assert_eq!(aggregated_tensor, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(input_sizes, vec![2, 3, 1]);
    }
}
