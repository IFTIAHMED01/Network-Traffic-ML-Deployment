# ============================================================
# Network Traffic Machine Learning Deployment
# Docker Container Configuration
#
# Author: Ifti Ahmed
#
# Purpose:
# Package the FastAPI backend, Streamlit frontend, trained
# machine learning models and locked Python dependencies
# into a portable Docker container.
# ============================================================


# 1. BASE IMAGE
# ------------------------------------------------------------
# Use a lightweight Python image matching the model training
# and backend development environment.

FROM python:3.13.18-slim


# 2. ENVIRONMENT CONFIGURATION
# ------------------------------------------------------------
# Prevent unnecessary Python bytecode files.
# Enable immediate application log output.
# Disable pip package caching.
# Configure internal backend communication.

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_URL=http://127.0.0.1:8000


# 3. WORKING DIRECTORY
# ------------------------------------------------------------
# Define the application directory inside the container.

WORKDIR /app


# 4. DEPENDENCY INSTALLATION
# ------------------------------------------------------------
# Copy the locked dependency file before application files
# to improve Docker layer caching.

COPY requirements-lock.txt .

# Install the exact recorded Python package versions.

RUN python -m pip install -r requirements-lock.txt


# 5. APPLICATION FILES
# ------------------------------------------------------------
# Copy backend, frontend, model artifacts and configuration.

COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY artifacts/ ./artifacts/
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY start.sh ./start.sh


# 6. CONTAINER USER CONFIGURATION
# ------------------------------------------------------------
# Create a non-root user to reduce unnecessary privileges.

RUN useradd --create-home appuser && \
    chown -R appuser:appuser /app

USER appuser


# 7. NETWORK CONFIGURATION
# ------------------------------------------------------------
# Expose only the Streamlit frontend port.
# The FastAPI backend remains internal to the container.

EXPOSE 8501


# 8. CONTAINER HEALTH CHECK
# ------------------------------------------------------------
# Verify that both the backend and frontend are responding.

HEALTHCHECK --interval=30s --timeout=10s \
    --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4); urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"


# 9. APPLICATION STARTUP
# ------------------------------------------------------------
# Start both application services using the startup script.

CMD ["bash", "/app/start.sh"]