use tokio::sync::{mpsc, oneshot};

pub mod batcher;
pub mod server;

pub struct BatchRequest {
    pub tensor_data: Vec<f32>,
    pub response_channel: oneshot::Sender<Vec<f32>>,
}

pub struct StreamRequest {
    pub tensor_data: Vec<f32>,
    pub stream_tx: mpsc::Sender<Vec<f32>>,
}
