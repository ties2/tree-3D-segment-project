#!/usr/bin/env bash
# ============================================================
# Peren 2.0 — Deployment Script
# ============================================================
set -euo pipefail

IMAGE_NAME="peren2"
TAG="${1:-latest}"

echo "🍐 Building Docker image: ${IMAGE_NAME}:${TAG}"
docker build -t "${IMAGE_NAME}:${TAG}" .

echo "🚀 Starting services..."
docker-compose up -d

echo "✅ API available at http://localhost:8000"
echo "📊 MLflow UI at http://localhost:5000"
echo ""
echo "Test with:"
echo "  curl -X POST http://localhost:8000/predict -F 'file=@test_image.png'"
