# Plant disease detection API (FastAPI + PyTorch, CPU).
# Works on Hugging Face Spaces (Docker SDK), Render, Railway, or any Docker host.
#
#   docker build -t plant-api .
#   docker run -p 7860:7860 -e PLANT_API_KEY=change-me plant-api
#
# Build context must be the project root (see .dockerignore for what is excluded).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface

# HF Spaces runs containers as UID 1000; use the same user everywhere.
RUN useradd -m -u 1000 user
WORKDIR /app

# CPU-only torch keeps the image ~2 GB smaller than the default CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.14.0 torchvision==0.29.0
COPY deployment/requirements-api.txt /tmp/requirements-api.txt
RUN pip install -r /tmp/requirements-api.txt

# Application code and config
COPY --chown=user config/ config/
COPY --chown=user training/ training/
COPY --chown=user deployment/ deployment/

# Inference weights + label maps only (legacy/checkpoint files are excluded)
COPY --chown=user models/crop_classifier/best.pt models/crop_classifier/class_to_idx.json models/crop_classifier/
COPY --chown=user models/disease_classifier/ models/disease_classifier/
# Used to detect single-class crops (e.g. healthy-only) in the model loader
COPY --chown=user data/processed/manifest.csv data/processed/manifest.csv

RUN mkdir -p deployment/rag/vector_store && chown -R user:user /app
USER user

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"7860\")}/health')"

CMD ["sh", "-c", "uvicorn deployment.api.app:app --host 0.0.0.0 --port ${PORT}"]
