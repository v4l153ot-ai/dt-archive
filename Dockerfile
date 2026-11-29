# Visual Atlas — Search API Dockerfile
# Containerized Python API for text embedding and search orchestration
# Uses the same CLIP model + preprocessing as the local pipeline

FROM python:3.12-slim AS base

# Install system deps for open_clip / torch on ARM
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements (built from pyproject.toml)
COPY pyproject.toml ./
COPY pipeline/ ./pipeline/
COPY api/ ./api/

# Install Python deps (uv is fastest)
RUN pip install --no-cache-dir uv && \
    uv pip install --system \
    fastapi uvicorn \
    torch torchvision open-clip-torch \
    Pillow pillow-avif-plugin numpy pandas \
    scikit-learn umap-learn

# Environment
ENV PORT=8000
ENV CLIP_MODEL=ViT-L-14
ENV CLIP_PRETRAINED=openai
ENV PYTHONUNBUFFERED=1

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

EXPOSE ${PORT}

CMD ["python", "-m", "uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
