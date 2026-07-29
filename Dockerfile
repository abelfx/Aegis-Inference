FROM rust:bookworm AS builder
RUN apt-get update && apt-get install -y protobuf-compiler && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN cargo build --release --bin inference_proxy --bin worker

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y ca-certificates && rm -rf /var/lib/apt/lists/*

# Copy only the compiled binaries from the builder stage
COPY --from=builder /app/target/release/inference_proxy /usr/local/bin/inference_proxy
COPY --from=builder /app/target/release/worker /usr/local/bin/worker

EXPOSE 50051 50052 9090
