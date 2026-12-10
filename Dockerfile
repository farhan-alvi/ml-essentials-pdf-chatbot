FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/app/.cache/huggingface

# CPU-only PyTorch keeps the image small (sentence-transformers needs torch)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data/pdf ./data/pdf
COPY data/figure_descriptions.json ./data/figure_descriptions.json

# Build the index at image build time (downloads the embedding model once)
RUN python -m app.ingest.build_index

EXPOSE 8000
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
