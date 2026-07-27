use tokio::sync::oneshot;

pub mod server;
pub mod batcher;

pub struct BatchRequest {
    pub tensor_data: Vec<f32>,
    pub response_channel: oneshot::Sender<Vec<f32>>,
}