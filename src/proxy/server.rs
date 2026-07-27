use tonic::{Request, Response, Status};
use tokio::sync::{mpsc, oneshot};
use tracing::{info, error};
use metrics::{counter, histogram};
use std::time::{Duration, Instant};
use super::BatchRequest;

use crate::inference::inference_service_server::InferenceService;
use crate::inference::{PredictRequest, PredictResponse};

#[derive(Clone)]
pub struct MyInferenceProxy {
    // channel to send batch requests to the batcher
    request_tx: mpsc::Sender<BatchRequest>,
}

impl MyInferenceProxy {
    pub fn new(request_tx: mpsc::Sender<BatchRequest>) -> Self {
        Self {
            request_tx,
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

        if let Err(_) = self.request_tx.send(batch_req).await {
            tracing::error!("Failed to send request to batcher. Batcher might be down.");
            return Err(Status::internal("Internal Server Error: Router Offline."));
        }

        let result_data = match rx.await {
            Ok(data) => data,
            Err(_) => {
                tracing::error!("Failed to receive response: GPU Worker failed to process batch.");
                return Err(Status::internal("Internal Server Error: GPU Processing Failed."));
            }
        };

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