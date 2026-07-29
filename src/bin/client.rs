pub mod inference {
    tonic::include_proto!("inference");
}

use inference::PredictRequest;
use inference::inference_service_client::InferenceServiceClient;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Connecting to the Inference Proxy server...");

    let proxy_addr =
        std::env::var("PROXY_ADDRESS").unwrap_or_else(|_| "http://[::1]:50051".to_string());
    let mut client = InferenceServiceClient::connect(proxy_addr).await?;

    // dummy data to be sent to the server for inference
    let my_data = vec![1.0, 2.0, 3.0, 4.0];

    println!("Sending data to the server for inference: {:?}", my_data);

    let request = tonic::Request::new(PredictRequest {
        tensor_data: my_data,
    });

    let response = client.predict(request).await?;

    println!(
        "Received response from the server: {:?}",
        response.into_inner().tensor_data
    );

    Ok(())
}
