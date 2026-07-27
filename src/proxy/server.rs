use tonic::{Request, Response, Status};
use tokio::sync::{mpsc, oneshot};
use tracing::{info};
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