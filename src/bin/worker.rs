use tonic::{Request, Response, Status, transport::Server};

pub mod inference {
    tonic::include_proto!("inference");
}
use inference::inference_service_server::{InferenceService, InferenceServiceServer};
use inference::{PredictRequest, PredictResponse};

#[derive(Default)]
pub struct GpuWorker {}

#[tonic::async_trait]
impl InferenceService for GpuWorker {
    async fn predict(
        &self,
        request: Request<PredictRequest>,
    ) -> Result<Response<PredictResponse>, Status> {
        let req_data = request.into_inner();

        println!(
            "Worker Node received a batch of {} items to process!",
            req_data.tensor_data.len()
        );

        // here you would call your GPU inference code / dummy for now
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
    let args: Vec<String> = std::env::args().collect();

    let port = if args.len() > 1 {
        args[1].clone()
    } else {
        "50052".to_string()
    };

    let listen_addr =
        std::env::var("WORKER_LISTEN_ADDR").unwrap_or_else(|_| format!("[::1]:{}", port));

    let addr = listen_addr.parse()?;

    let worker = GpuWorker::default();

    println!("GPU Worker Node listening on {}", addr);

    Server::builder()
        .add_service(InferenceServiceServer::new(worker))
        .serve(addr)
        .await?;

    Ok(())
}
