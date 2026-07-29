use tokio::sync::oneshot;

pub mod batcher;
pub mod server;

pub struct BatchRequest {
    pub tensor_data: Vec<f32>,
    pub response_channel: oneshot::Sender<Vec<f32>>,
}
