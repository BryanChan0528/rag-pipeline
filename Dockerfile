FROM python:3.12-slim

WORKDIR /app

# libgomp1 is required at runtime by faiss/torch
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py rag_pipeline.py ./

EXPOSE 7860

CMD ["python", "app.py"]
