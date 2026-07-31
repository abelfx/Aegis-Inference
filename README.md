# Aegis Inference

A high-performance, distributed AI inference proxy and load balancer written in Rust.

Aegis Inference is designed to sit between client applications and GPU worker nodes, handling request batching, load balancing, streaming, and zero-copy memory transfers to maximize GPU utilization and minimize latency.

## Architecture Highlights

- **Dynamic & Continuous Batching**: Aggregates concurrent client requests into optimal batch sizes in real-time, utilizing a rolling queue to prevent static timeout bottlenecks.
- **Multi-Worker Load Balancing**: Distributes inference workloads across a pool of connected GPU worker nodes using a Round-Robin routing strategy.
- **Server-Side Streaming**: Supports direct, batcher-bypassed streaming responses (e.g., for LLM token generation) directly from the worker to the client.
- **Zero-Copy Shared Memory**: Leverages POSIX Shared Memory to pass massive tensor payloads directly to local worker nodes in-memory, eliminating gRPC serialization and network transfer overhead.
- **Observability**: Built-in Prometheus metrics exporter (`/metrics`) and asynchronous non-blocking logging via the `tracing` ecosystem.
- **High Concurrency**: Built entirely on the `tokio` asynchronous runtime and `tonic` gRPC framework.

## Getting Started

### Prerequisites

- Rust (1.70+)
- Protocol Buffers Compiler (`protoc`)
- Docker & Docker Compose (optional, for containerized deployment)

### Local Development

1. **Start a GPU Worker Node:**
   ```bash
   cargo run --bin worker
   ```
   *By default, the worker listens on `[::1]:50052`.*

2. **Start the Inference Proxy:**
   ```bash
   cargo run --bin inference_proxy
   ```
   *The proxy will connect to the worker and listen for client requests on `[::1]:50051`. Prometheus metrics are exposed on `0.0.0.0:9000`.*

3. **Run the Test Client:**
   ```bash
   cargo run --bin client
   ```
   *The client will dispatch requests to the proxy to validate standard batching and streaming endpoints.*

### Docker Deployment

The project includes a multi-stage `Dockerfile` and a `docker-compose.yml` configuration for seamless containerized orchestration.

1. **Build and spin up the cluster:**
   ```bash
   docker-compose up --build -d
   ```

2. **Cluster Topology:**
   - **proxy**: Exposed on port `50051` (gRPC) and `9000` (Prometheus Metrics).
   - **worker-1**: Internal worker node.
   - **worker-2**: Internal worker node.

3. **View Logs:**
   ```bash
   docker-compose logs -f proxy
   ```

4. **Tear down the cluster:**
   ```bash
   docker-compose down
   ```

## CI/CD Pipeline

The repository enforces strict quality checks via GitHub Actions. On every push and pull request to the `main` branch, the CI pipeline automatically:
- Formats the codebase (`cargo fmt --all -- --check`)
- Lints with strict warnings (`cargo clippy --all-targets --all-features`)
- Executes the test suite (`cargo test`)

Future development focuses on transforming the core engine into a production-ready Vector Embeddings API (RAG Engine) utilizing ONNX Runtime, fronted by an Axum REST HTTP layer.
