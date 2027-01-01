#!/usr/bin/env bash

# ============================================================
# Network Traffic Machine Learning Deployment
# Container Startup Script
#
# Author: Ifti Ahmed
#
# Purpose:
# Start and manage the FastAPI backend and Streamlit frontend
# within a single Docker container.
# ============================================================


# 1. SHELL CONFIGURATION
# ------------------------------------------------------------
# Stop execution when an unexpected command failure occurs.

set -euo pipefail


# 2. PROCESS CLEANUP
# ------------------------------------------------------------
# Stop both application services when the container shuts down.

cleanup() {

    echo "Stopping application services..."

    kill "${BACKEND_PID:-}" "${FRONTEND_PID:-}" \
        2>/dev/null || true

    wait 2>/dev/null || true
}

# Register shutdown handlers.

trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT


# 3. START FASTAPI BACKEND
# ------------------------------------------------------------
# Bind the backend to the internal loopback interface.

echo "Starting FastAPI backend..."

python -m uvicorn backend.main:app \
    --host 127.0.0.1 \
    --port 8000 &

# Record the backend process identifier.

BACKEND_PID=$!


# 4. START STREAMLIT FRONTEND
# ------------------------------------------------------------
# Allow the frontend to receive connections through the
# published Docker container port.

echo "Starting Streamlit frontend..."

python -m streamlit run frontend/app.py \
    --server.address 0.0.0.0 \
    --server.port 8501 \
    --server.headless true &

# Record the frontend process identifier.

FRONTEND_PID=$!


# 5. PROCESS MANAGEMENT
# ------------------------------------------------------------
# Keep the container running while both services operate.
# If either service exits, shut down the remaining service.

wait -n "$BACKEND_PID" "$FRONTEND_PID"