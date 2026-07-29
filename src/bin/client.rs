pub mod inference {
    tonic::include_proto!("inference");
}

use inference::inference_service_client::InferenceServiceClient;
use inference::PredictRequest;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Connecting to the Inference Proxy server...");

    let mut client = InferenceServiceClient::connect("http://0.0.0.0:50051").await?;

    // dummy data to be sent to the server for inference
    let my_data = vec![1.0, 2.0, 3.0, 4.0];

    println!("Sending data to the server for inference: {:?}", my_data);

    let request = tonic::Request::new(PredictRequest {
        tensor_data: my_data,
    });

    let response = client.predict(request).await?;

    println!("Received response from the server: {:?}", response.into_inner().tensor_data);

    Ok(())
}