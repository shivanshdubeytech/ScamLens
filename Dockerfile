FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

# Create non-root user (UID 1000 required by Hugging Face Spaces Docker SDK)
RUN useradd -m -u 1000 user

# Install slim API + ML runtime dependencies first for Docker layer caching
COPY requirements-api.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-api.txt

# Copy backend application, ML modules, frontend index.html, and training split
COPY src/ ./src/
COPY api/ ./api/
COPY index.html ./index.html
COPY data/processed/train.csv ./data/processed/train.csv
COPY data/frozen/ ./data/frozen/
COPY data/FROZEN.md ./data/FROZEN.md

# Build baseline fallback and calibrated scamlens_v2.0.joblib inside the image
RUN mkdir -p ./models \
    && python -m src.models.baseline \
    && python -m src.models.train_v2 \
    && chown -R user:user /app

USER user

EXPOSE 7860

# Disable Uvicorn default access log so privacy-safe middleware handles sanitized logging (NFR2)
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-7860} --no-access-log"]
