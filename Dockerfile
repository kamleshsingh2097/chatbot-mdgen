# syntax=docker/dockerfile:1
FROM python:3.11-slim

# Prevent Python from writing .pyc files and buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GEMINI_MODEL=gemini-3.6-flash \
    GEMINI_ENDPOINT=https://generativelanguage.googleapis.com/v1beta/openai/ \
    STORAGE_DIR=/app/data \
    HF_HOME=/app/hf_cache

# Install only the runtime library required by FAISS
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency list first to leverage Docker layer caching
COPY requirements.txt .

# Install CPU PyTorch and dependencies in a single pass with pip caching
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    torch \
    -r requirements.txt

# Pre-download and cache model weights inside the Docker image layer
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Copy the application source code
COPY . .

# Create the persistence directory for FAISS and records.json
RUN mkdir -p /app/data

# Expose default FastAPI port
EXPOSE 8000

# Start Uvicorn pointing to rag_app:app
CMD ["uvicorn", "rag_app:app", "--host", "0.0.0.0", "--port", "8000"]



# Dockerfile
# ────────────────────────────────────────

# CMD
# ↓
# "Start my application and make Uvicorn listen on port 8000"

# EXPOSE 8000
# ↓
# "This container is intended to receive traffic on port 8000"

# docker run -p 8001:8000
# ↓
# "Connect my Mac's port 8001 to the container's port 8000"
