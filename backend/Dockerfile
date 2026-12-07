FROM python:3.11-slim

WORKDIR /app

# Install OS packages (Tesseract enables scanned-PDF OCR fallback)
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc curl tesseract-ocr tesseract-ocr-eng && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install CPU-only PyTorch first to avoid pulling 2+ GB of CUDA libraries
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

# Install backend dependencies
RUN pip install --no-cache-dir -r requirements.txt

ENV HF_HOME=/opt/huggingface
ARG PREWARM_LOCAL_MODELS=1
RUN if [ "$PREWARM_LOCAL_MODELS" = "1" ]; then \
      python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('intfloat/multilingual-e5-small'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)"; \
    fi

# Create non-root runtime user and persistent /data mount directory
RUN useradd --create-home --uid 10001 quantiva && \
    mkdir -p /data /opt/huggingface && \
    chown -R quantiva:quantiva /app /data /opt/huggingface

COPY --chown=quantiva:quantiva . .
USER quantiva

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    QUANTIVA_SERVER_MODE=web \
    QUANTIVA_DATA_DIR=/data \
    HOST=0.0.0.0 \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=5 \
  CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/v1/system/health', timeout=4)"

CMD ["sh", "-c", "exec uvicorn app.main:app --host ${HOST:-0.0.0.0} --port ${PORT:-8000}"]
