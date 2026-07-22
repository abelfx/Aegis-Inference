use tonic::{Request, Response, Status, transport::Server};
use tokio::sync::{mpsc, oneshot};
use std::time::Duration;
use tonic::transport::Channel;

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
        println!("Got a request: {:?}", request);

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
    mut worker_client: InferenceServiceClient<Channel>
) {
    let mut current_batch = Vec::new();
    let mut response_channels = Vec::new();
    let mut input_sizes = Vec::new();

    println!("Batch processor initialized and waiting for requests...");
    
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
            println!("Processing batch of size: {}", response_channels.len());

            let request = tonic::Request::new(PredictRequest {
                tensor_data: current_batch.clone(),
            });
            let worker_response = worker_client.predict(request).await.unwrap();
            let processed_batch = worker_response.into_inner().tensor_data;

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
    let addr = "[::1]:50051".parse()?;

    // establish a connection to the worker node
    let worker_client = InferenceServiceClient::connect("http://[::1]:50052").await?;

    // initialize mpsc channel for batching
    let (tx, rx) = mpsc::channel(100);

    tokio::spawn(async move {
        run_batcher(rx, worker_client).await;
    });

    let proxy = MyInferenceProxy {
        request_tx: tx,
    };

    println!("Inference Proxy listening on {}", addr);

    Server::builder()
        .add_service(InferenceServiceServer::new(proxy))
        .serve(addr)
        .await?;
    
    Ok(())
}
