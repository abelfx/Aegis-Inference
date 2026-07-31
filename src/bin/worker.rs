use tonic::{Request, Response, Status, transport::Server};
use std::pin::Pin;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::Stream;
use std::time::Duration;
use shared_memory::*;
use tracing::info;

pub mod inference {
    tonic::include_proto!("inference");
}
use inference::inference_service_server::{InferenceService, InferenceServiceServer};
use inference::{PredictRequest, PredictResponse, StreamChunk};

#[derive(Default)]
pub struct GpuWorker {}

#[tonic::async_trait]
impl InferenceService for GpuWorker {
    async fn predict(
        &self,
        request: Request<PredictRequest>,
    ) -> Result<Response<PredictResponse>, Status> {
        let req_data = request.into_inner();

        if !req_data.shm_name.is_empty() {
            info!("Worker Node received ZERO-COPY request via shared memory: {}", req_data.shm_name);
            
            let shmem = ShmemConf::new().os_id(&req_data.shm_name).open().map_err(|e| {
                Status::internal(format!("Failed to open shared memory: {}", e))
            })?; // Consumer just opens the existing shmem.

            let num_elements = req_data.shm_size as usize / std::mem::size_of::<f32>();
            
            // Process in-place! True zero-copy!
            unsafe {
                let ptr = shmem.as_ptr() as *mut f32;
                let slice = std::slice::from_raw_parts_mut(ptr, num_elements);
                for x in slice.iter_mut() {
                    *x *= 2.0;
                }
            }

            let response = PredictResponse {
                tensor_data: vec![],
                shm_name: req_data.shm_name,
                shm_size: req_data.shm_size,
            };

            Ok(Response::new(response))
        } else {
            info!(
                "Worker Node received a regular network batch of {} items to process!",
                req_data.tensor_data.len()
            );

            let result_data: Vec<f32> = req_data.tensor_data.iter().map(|x| x * 2.0).collect();

            let response = PredictResponse {
                tensor_data: result_data,
                shm_name: "".to_string(),
                shm_size: 0,
            };

            Ok(Response::new(response))
        }
    }

    type PredictStreamStream = Pin<Box<dyn Stream<Item = Result<StreamChunk, Status>> + Send>>;

    async fn predict_stream(
        &self,
        request: Request<PredictRequest>,
    ) -> Result<Response<Self::PredictStreamStream>, Status> {
        let req_data = request.into_inner();
        let chunk_size = 2;

        let (tx, rx) = tokio::sync::mpsc::channel(32);

        tokio::spawn(async move {
            let chunks: Vec<&[f32]> = req_data.tensor_data.chunks(chunk_size).collect();
            let total_chunks = chunks.len();

            for (i, chunk) in chunks.into_iter().enumerate() {
                let processed: Vec<f32> = chunk.iter().map(|x| x * 2.0).collect();
                let is_final = i == total_chunks - 1;

                tokio::time::sleep(Duration::from_millis(500)).await;

                let stream_chunk = StreamChunk {
                    tensor_data: processed,
                    is_final,
                };

                if tx.send(Ok(stream_chunk)).await.is_err() {
                    break;
                }
            }
        });

        let stream = ReceiverStream::new(rx);
        Ok(Response::new(Box::pin(stream)))
    }
}


#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // initialize tracing
    tracing_subscriber::fmt::init();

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

    info!("GPU Worker Node listening on {}", addr);

    Server::builder()
        .add_service(InferenceServiceServer::new(worker))
        .serve(addr)
        .await?;

    Ok(())
}
