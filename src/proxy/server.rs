use super::BatchRequest;
use metrics::{counter, histogram};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};
use tonic::{Request, Response, Status, transport::Channel};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tracing::info;

use crate::inference::inference_service_server::InferenceService;
use crate::inference::inference_service_client::InferenceServiceClient;
use crate::inference::{PredictRequest, PredictResponse, StreamChunk};

#[derive(Clone)]
pub struct MyInferenceProxy {
    // channel to send batch requests to the batcher
    request_tx: mpsc::Sender<BatchRequest>,
    worker_clients: Vec<InferenceServiceClient<Channel>>,
    next_worker_index: Arc<AtomicUsize>,
}

impl MyInferenceProxy {
    pub fn new(request_tx: mpsc::Sender<BatchRequest>, worker_clients: Vec<InferenceServiceClient<Channel>>) -> Self {
        Self { 
            request_tx, 
            worker_clients,
            next_worker_index: Arc::new(AtomicUsize::new(0))
        }
    }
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

        if self.request_tx.send(batch_req).await.is_err() {
            tracing::error!("Failed to send request to batcher. Batcher might be down.");
            return Err(Status::internal("Internal Server Error: Router Offline."));
        }

        let result_data = match rx.await {
            Ok(data) => data,
            Err(_) => {
                tracing::error!("Failed to receive response: GPU Worker failed to process batch.");
                return Err(Status::internal(
                    "Internal Server Error: GPU Processing Failed.",
                ));
            }
        };

        let duration = start_time.elapsed().as_secs_f64();
        histogram!("proxy_request_duration_seconds").record(duration);
        info!("Request processed in {:.3} seconds.", duration);

        // generate a response
        let response = PredictResponse {
            tensor_data: result_data,
            shm_name: "".to_string(),
            shm_size: 0,
        };

        Ok(Response::new(response))
    }

    type PredictStreamStream = tonic::Streaming<StreamChunk>;

    async fn predict_stream(
        &self,
        request: Request<PredictRequest>,
    ) -> Result<Response<Self::PredictStreamStream>, Status> {
        info!("Received a STREAMING request from a client.");
        
        if self.worker_clients.is_empty() {
            return Err(Status::internal("No workers available"));
        }

        let idx = self.next_worker_index.fetch_add(1, Ordering::Relaxed) % self.worker_clients.len();
        let mut worker_client = self.worker_clients[idx].clone();

        info!("Forwarding streaming request directly to worker #{}...", idx + 1);

        let response = worker_client.predict_stream(request).await?;

        Ok(response)
    }
}
