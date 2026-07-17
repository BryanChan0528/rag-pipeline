---
title: Rag Pipeline
emoji: 😻
colorFrom: indigo
colorTo: red
sdk: gradio
sdk_version: 6.20.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# PDF Q&A with hybrid retrieval + reranking

Upload a PDF, then ask questions about it. Retrieval combines dense
(bi-encoder + FAISS) and keyword (BM25) search, reranked with a
cross-encoder, and answers are generated via OpenRouter.

## Run locally

```
pip install -r requirements.txt
set OPENROUTER_API_KEY in a .env file
python app.py
```
