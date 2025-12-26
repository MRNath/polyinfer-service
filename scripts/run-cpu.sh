#!/bin/bash
# CPU-Only Inference Service Startup Script
# For disaster recovery deployment without GPU

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Load environment variables
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

# Check if model exists
MODEL_PATH="./model_repository/dect_model/1/model.onnx"
if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model file not found: $MODEL_PATH"
    echo "Please ensure the ONNX model is present before starting."
    exit 1
fi

echo "=========================================="
echo "  CPU-Only Inference Service"
echo "  For Disaster Recovery"
echo "=========================================="
echo ""
echo "Model: $MODEL_PATH"
echo "Port: ${API_PORT:-8080}"
echo ""

# Build and start
docker compose -f docker-compose.cpu.yml up --build -d

echo ""
echo "Service started. Check status with:"
echo "  docker compose -f docker-compose.cpu.yml logs -f"
echo ""
echo "Test health:"
echo "  curl http://localhost:${API_PORT:-8080}/health"
echo ""
