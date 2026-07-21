use tonic::{Request, Response, Status, transport::Server};

pub mod inference {
    tonic::include_proto!("inference");
}

use inference::inference_service_server::{InferenceService, InferenceServiceServer};
use inference::{PredictRequest, PredictResponse};

#[derive(Default)]
pub struct MyInferenceProxy {}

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

        // dummy inference logic: multiply input by 2
        let result_data: Vec<f32> = req_data.tensor_data.iter().map(|x| x * 2.0).collect();

        // generate a response 
        let response = PredictResponse {
            tensor_data: result_data,
        };

        Ok(Response::new(response))

    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let addr = "[::1]:50051".parse()?;

    let proxy = MyInferenceProxy::default();
    println!("Inference Proxy listening on {}", addr);

    Server::builder()
        .add_service(InferenceServiceServer::new(proxy))
        .serve(addr)
        .await?;
    
    Ok(())
}
