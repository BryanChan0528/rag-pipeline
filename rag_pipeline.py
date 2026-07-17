import faiss
import numpy as np
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
import os
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()

class RAGPipeline:
    """to ingest a pdf, then retrieve with hybrid search + rerank, output with llm"""
    
    def __init__(self):
        # to load heavy recourse once the app started
        self.embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")
        self.reranker = CrossEncoder("BAAI/bge-reranker-base")
        self.client = OpenAI(
            base_url = "https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
        )
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size = 1000, chunk_overlap = 200,
            separators = ["\n\n", "\n", ". ", " ", ""],
        )
        
        # set doc as empty until ingest happen
        self.documents = []
        self.index = None
        self.bm25 = None
        
    @property
    def is_ready(self):
        """to allow frontend to check if there is any pdf indexed"""
        return self.index is not None
    
    def ingest(self, pdf_path):
        # pdf > split into chunks --> bi-encoder (embed) > vectors  > FAISS index   (semantic search)
        #                         |-> tokenize (lowercase + split)  > BM25 index    (keyword search)

        reader = PdfReader(pdf_path)
        raw_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        self.documents = self.splitter.split_text(raw_text)
        
        embeddings = self.embedder.encode(self.documents).astype("float32")
        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(embeddings)
        
        self.bm25 = BM25Okapi([doc.lower().split() for doc in self.documents])
        return len(self.documents)
    
    def retrive(self, question, k_dense=10, k_bm25=10, k_final=3):
        query_vec = self.embedder.encode([question]).astype("float32")
        _, indices = self.index.search(query_vec, min(k_dense, len(self.documents)))
        dense_candidates = [self.documents[i] for i in indices[0]]
        
        bm25_scores = self.bm25.get_scores(question.lower().split())
        bm25_top = sorted(range(len(bm25_scores)),
                          key=lambda i: bm25_scores[i], reverse=True)[:k_bm25]
        bm25_candidates = [self.documents[i] for i in bm25_top]
        
        candidates = list(dict.fromkeys(dense_candidates + bm25_candidates))
        scores = self.reranker.predict([[question, c] for c in candidates])
        reranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [{"text": t, "score": float(s)} for t, s in reranked[:k_final]]
    
    def answer(self, question):
        retrieved = self.retrive(question)
        context = "\n".join(f"- {r['text']}" for r in retrieved)
        system_prompt = f"""You are a helpful support assistant.
Answer ONLY using the context below.
If the answer is not in the context, say: 'I don't have that information.'

Context:
{context}"""

        response = self.client.chat.completions.create(
            model="openrouter/auto",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
        )
        return response.choices[0].message.content, retrieved