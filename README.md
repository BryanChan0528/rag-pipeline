---
title: Rag Pipeline
sdk: gradio
sdk_version: 6.20.0
python_version: "3.12"
app_file: app.py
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

---

## Architecture Diagram
 
```mermaid
flowchart TD
    A[PDF Upload] --> B[Chunking<br/>RecursiveCharacterTextSplitter<br/>1000 chars, 200 overlap]
    B --> C1[Dense Index<br/>bge-base-en-v1.5 → FAISS]
    B --> C2[Keyword Index<br/>BM25Okapi]
 
    subgraph Retrieval["Hybrid Retrieval"]
        C1 --> D[Merge candidates<br/>dedup dense + BM25]
        C2 --> D
        D --> E[Rerank<br/>bge-reranker-base cross-encoder]
    end
 
    E --> F{Agent Loop}
 
    subgraph Agent["Agentic Control"]
        F --> R{Needs retrieval?<br/>route}
        R -- no --> G1[Generate direct answer]
        R -- yes --> H[Retrieve top-k]
        H --> J{Grade: does context<br/>answer the question?}
        J -- yes --> K[Generate grounded answer]
        J -- no, retries left --> L[Rewrite query]
        L --> H
        J -- no, retries exhausted --> M[Generate best-effort answer<br/>+ flag low confidence]
    end
 
    G1 --> N[Answer + Agent Trace + Sources]
    K --> N
    M --> N
```

## Thought Process & Implementation Flow
 
The system was built in two stages, deliberately kept as two separate code paths so the difference between them is visible rather than hidden inside one "smart" function.
 
**Stage 1: Traditional RAG pipeline (`notebook/rag_pipeline.ipynb`).**
This is the baseline: chunk --> embed --> retrieve --> generate, single pass, no self-checking. It exists to establish a working retrieval foundation before adding any agentic behavior on top, and to give a clear "before" state for the comparison below.
 
**Stage 2: Agentic wrapper (`rag_pipeline.py` - `RAGAgent`).**
Rather than replacing the pipeline, `RAGAgent` wraps `RAGPipeline` and adds a control loop around it:
 
1. **Route (`needs_retrieval`)**: an LLM call decides whether the question actually needs document lookup at all (e.g. "hello" vs "what's the refund window?"). This avoids wasting a retrieval pass on conversational input.
2. **Retrieve**: hybrid search: FAISS (dense/semantic) and BM25 (keyword/lexical) are queried in parallel and merged. This was a deliberate choice over dense-only retrieval where BM25 catches exact terms (policy numbers, names, acronyms) that embeddings can blur, while dense search catches paraphrased questions that don't share vocabulary with the source text.
3. **Rerank**: the merged candidate pool is passed through a cross-encoder (`bge-reranker-base`), which scores query-passage pairs jointly rather than by embedding distance. Bi-encoders are fast but approximate at ranking; the cross-encoder is slower but far more accurate at ordering, so it is used only on the shortlist, not the whole corpus where a standard bi-encoder then cross-encoder cost/accuracy tradeoff.
4. **Grade (`grade_retrieval`)**: before generating an answer, the agent asks the LLM whether the retrieved passages actually contain the answer. This is the core "agentic" difference from traditional RAG: retrieval is not trusted blindly.
5. **Rewrite (`rewrite_query`) and retry**: if grading fails, the query is reformulated (up to `max_retries`) and retrieval runs again. This handles the common failure mode where the user's phrasing does not match the document's phrasing.
6. **Generate**: the final answer is produced strictly from the retrieved context, with an explicit instruction to say "I don't have that information" rather than hallucinate when context is insufficient — this holds even in the exhausted-retries fallback path.
Every decision in the trace (route decision, number of retrieval attempts, rewritten queries, whether retries were exhausted) is surfaced back to the UI (`app.py`) rather than hidden, so the agent's reasoning is inspectable during the demo, not just its final answer.

---

## Traditional RAG vs Agentic RAG
| Dimension | Traditional RAG | Agentic RAG (this system) |
|---|---|---|
| **Retrieval trust** | Retrieved chunks are used as-is; no verification step | Retrieved chunks are graded by the LLM before being trusted |
| **Failure handling** | If retrieval misses, the model answers from bad context (or hallucinates) | Failed retrieval triggers query rewriting and a retry, up to a limit |
| **Query handling** | The user's original question is used directly for search | Queries can be reformulated mid-flow if the original phrasing doesn't retrieve well |
| **Routing** | Every question goes through the retrieval pipeline, even greetings/small talk | An initial routing step decides whether retrieval is needed or not |
| **Control flow** | Linear: retrieve --> generate | Loop with conditional branches: route --> retrieve --> grade --> (rewrite --> retrieve --> grade)* --> generate |
| **Transparency** | Typically just returns an answer | Returns an answer *and* a trace of what the agent decided at each step |
| **Cost/latency** | Lower as one retrieval pass, one generation call | Higher as extra LLM calls for routing, grading, and possible rewrites, in exchange for higher reliability |
| **Best suited for** | Simple, well-scoped corpora where queries closely match document phrasing | Corpora where phrasing mismatches are common, or where wrong answers are costly and worth paying extra latency to avoid |
 
**Discussion.** The core distinction is not the retrieval mechanics (both use the same hybrid + rerank pipeline here) — it is that traditional RAG treats retrieval as a single deterministic step it must accept the output of, while agentic RAG treats retrieval as an action the system can evaluate and redo. This trades latency and API cost for a meaningful reliability gain: instead of silently answering from irrelevant context, the agent gets a second (or third) chance to find the right passage before giving up, and honestly reports "I don't have that information" if it exhausts those attempts rather than fabricating an answer. 

---

## Agentic RAG: Investigation
 
"Agentic RAG" refers to RAG systems where an LLM-driven controller makes decisions about *how* to retrieve and *whether* the retrieved information is adequate, rather than retrieval being a fixed, one-shot step inside a static pipeline. Common patterns in agentic RAG systems (several of which are implemented here):
 
- **Routing**: deciding whether retrieval is needed or not, or which source/index to query (we have: `needs_retrieval`)
- **Self-grading / reflection**: the system critiques its own retrieved context before committing to an answer (we have: `grade_retrieval`)
- **Query rewriting / decomposition**: reformulating or splitting a query when initial retrieval fails (we have: `rewrite_query`; more advanced systems also decompose multi-part questions into sub-queries)
- **Iterative retrieval**: looping retrieve --> evaluate rather than a single pass (we have: bounded retry loop, `max_retries`)
- **Tool use / multi-source retrieval**: some agentic RAG systems can choose between multiple tools (web search, SQL, vector DB, APIs) per query; this system currently has a single retrieval tool (the hybrid PDF index).

The broader motivation for this pattern: naive RAG's biggest failure mode is not the LLM but it's silent retrieval failure. If the wrong chunk is retrieved, a good LLM will still confidently answer from bad context. Agentic RAG addresses this at the retrieval layer instead of trying to fix it with prompting alone, which is why the grading and rewrite steps are the most important additions in this system, not the generation step.

---

## Demo Video
<video width="640" height="360" controls>
  <source src="https://drive.google.com/file/d/19kU-kaRXP3NfpWz90loNfIfJ0WRUeGpo/view?usp=sharing" type="video/webm">
</video>

---

## Reference
https://medium.com/@akanshak/the-critical-role-of-rerankers-in-rag-98309f52abe5

---