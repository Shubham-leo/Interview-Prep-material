# RAG Interview Preparation — Fundamentals to Advanced

---

## 1. Basic RAG Flow (Naive RAG)

```
User Query → Embedding → Vector Search → Top-K Retrieval → Context + Query → LLM → Response
```

**Components:**
- **Document Loader** — ingest PDFs, web pages, docs
- **Chunking** — split documents into manageable pieces
- **Embedding Model** — convert chunks to vectors (e.g., OpenAI `text-embedding-3-small`, `BGE`, `E5`)
- **Vector Store** — store & search embeddings (FAISS, Pinecone, Weaviate, Chroma, Qdrant)
- **Retriever** — fetch top-K relevant chunks
- **Generator (LLM)** — produce answer using retrieved context

**Interview Q:** *What are the limitations of Naive RAG?*
- No query understanding/rewriting
- Fixed chunk sizes miss context
- No re-ranking — top-K by cosine similarity alone is noisy
- No answer validation / hallucination check
- Single-hop only — can't reason across multiple documents

---

## 2. Chunking Strategies (Critical Topic)

| Strategy | How it works | When to use |
|----------|-------------|-------------|
| **Fixed-size** | Split every N tokens with overlap | Simple, general purpose |
| **Recursive** | Split by separators (`\n\n`, `\n`, `.`, ` `) hierarchically | Most common default |
| **Semantic** | Group sentences by embedding similarity | When topic boundaries matter |
| **Document-based** | Respect natural boundaries (pages, sections, paragraphs) | Structured docs (PDF, HTML) |
| **Agentic / Proposition** | LLM extracts atomic propositions from text | High-quality, expensive |
| **Parent-Child** | Small chunks for retrieval, return parent chunk for context | Balance precision + context |

**Interview Q:** *How do you choose chunk size?*
- Too small → loses context, too large → dilutes relevance
- Typical: 256–1024 tokens, 10–20% overlap
- Depends on embedding model's context window
- Benchmark with your actual queries

---

## 3. Advanced RAG Techniques

### 3.1 Query Transformation

| Technique | Description |
|-----------|-------------|
| **Query Rewriting** | LLM rewrites vague queries into precise ones |
| **HyDE (Hypothetical Document Embedding)** | Generate a hypothetical answer, embed *that*, search with it |
| **Step-back Prompting** | Ask a more general question first, then use that context |
| **Sub-query Decomposition** | Break complex query into simpler sub-queries, retrieve for each |

```
Example — HyDE:
Query: "How does photosynthesis work?"
→ LLM generates hypothetical answer (even if imperfect)
→ Embed the hypothetical answer
→ Search vector DB with that embedding (better semantic match)
```

### 3.2 Retrieval Strategies

| Technique | Description |
|-----------|-------------|
| **Hybrid Search** | Combine dense (vector) + sparse (BM25/TF-IDF) retrieval |
| **Multi-vector Retrieval** | Store multiple embeddings per doc (summary + full text + questions) |
| **Contextual Retrieval** | Prepend document-level context to each chunk before embedding (Anthropic's approach) |
| **ColBERT** | Late-interaction model — token-level matching, more precise |
| **Ensemble Retrieval** | Run multiple retrievers, merge results with reciprocal rank fusion (RRF) |

**Interview Q:** *Why hybrid search?*
- Dense search is great for semantic similarity but misses exact keywords
- Sparse search (BM25) catches exact terms, acronyms, IDs
- Combine with RRF: `score = Σ 1/(k + rank_i)` where k=60 typically

### 3.3 Re-ranking

```
Query → Retrieve Top-100 (cheap) → Re-ranker scores each → Return Top-10 (precise)
```

- **Cross-encoder re-rankers** (e.g., Cohere Rerank, BGE-reranker, ColBERT)
- Much more accurate than bi-encoder similarity but expensive
- Two-stage pipeline: fast retrieval → precise re-ranking

### 3.4 Contextual Compression

- After retrieval, **compress/extract** only the relevant portions from each chunk
- Reduces noise in the LLM context window
- LLMChainExtractor, EmbeddingsFilter in LangChain

---

## 4. Advanced Architectures

### 4.1 Multi-hop / Iterative RAG

```
Query → Retrieve → Partial Answer → New Query → Retrieve More → Final Answer
```

- For questions requiring reasoning across multiple documents
- Example: "Compare the revenue growth of Company A and Company B in 2024"
- Needs retrieval for Company A, then Company B, then comparison

### 4.2 Self-RAG (Self-Reflective RAG)

```
Query → Retrieve → LLM generates + self-evaluates:
  1. Is retrieval needed? (Retrieve token)
  2. Is retrieved passage relevant? (IsRel token)
  3. Is response supported by passage? (IsSup token)
  4. Is response useful? (IsUse token)
```

- LLM decides *when* to retrieve, not every query
- LLM critiques its own output for groundedness
- Trained with special reflection tokens

### 4.3 CRAG (Corrective RAG)

```
Query → Retrieve → Evaluate Relevance:
  - If CORRECT → use retrieved docs
  - If AMBIGUOUS → refine query + re-retrieve
  - If INCORRECT → fall back to web search
```

- Adds a retrieval evaluator/grader
- Knowledge refinement: extract key info, strip noise
- Fallback strategies when retrieval fails

### 4.4 Adaptive RAG

- Routes queries to different strategies based on complexity:
  - Simple factual → direct retrieval
  - Multi-step reasoning → iterative RAG
  - Real-time info → web search augmented

### 4.5 Graph RAG

```
Documents → Extract Entities & Relations → Build Knowledge Graph
Query → Graph traversal + Vector search → LLM Answer
```

- Combines structured knowledge (graph) with unstructured (vectors)
- Better for questions about relationships between entities
- Microsoft's GraphRAG: builds community summaries for global questions

### 4.6 Agentic RAG

```
Query → Agent decides:
  → Which tool/retriever to use
  → Whether to search, calculate, or query a DB
  → Iterates until answer is satisfactory
```

- LLM as an orchestrator with access to multiple retrieval tools
- Can use SQL databases, APIs, vector stores, web search
- ReAct pattern: Reason → Act → Observe → Repeat

---

## 5. Evaluation (Frequently Asked in Interviews)

### RAG Triad (from TruLens/RAGAS):

| Metric | What it measures |
|--------|-----------------|
| **Context Relevance** | Are retrieved docs relevant to the query? |
| **Groundedness / Faithfulness** | Is the answer supported by retrieved context? |
| **Answer Relevance** | Does the answer actually address the query? |

### Key Metrics:

| Metric | Formula/Description |
|--------|-------------------|
| **Precision@K** | Relevant docs in top-K / K |
| **Recall@K** | Relevant docs in top-K / Total relevant docs |
| **MRR** | 1/rank of first relevant result |
| **NDCG** | Measures ranking quality with graded relevance |
| **Faithfulness** | % of claims in answer that are supported by context |
| **Answer Correctness** | Semantic similarity + factual overlap with ground truth |

### RAGAS Framework:
- Open-source evaluation framework
- Automatically evaluates without human labels (LLM-as-judge)
- Metrics: faithfulness, answer_relevancy, context_precision, context_recall

---

## 6. Production Considerations

### Scaling:
- **Approximate Nearest Neighbor (ANN)** — HNSW, IVF indexes for fast search
- **Quantization** — reduce vector size (float32 → int8) for memory savings
- **Sharding** — distribute vectors across nodes

### Caching:
- **Semantic cache** — cache similar queries (not just exact matches)
- Cache embeddings, retrieved contexts, and final answers at different levels

### Guardrails:
- Input validation (detect prompt injection)
- Output validation (check for hallucination, PII leakage)
- Citation/attribution back to source documents

### Monitoring:
- Track retrieval quality over time
- Monitor latency (embedding + retrieval + generation)
- Log user feedback for continuous improvement

---

## 7. Common Interview Questions

1. **How would you handle a document that's too large for a single chunk but contains interconnected information?**
   → Parent-child chunking, sliding window, or document summarization + full retrieval

2. **Your RAG system is hallucinating. How do you debug?**
   → Check retrieval quality first (are right docs retrieved?), then check if LLM is ignoring context. Add re-ranking, improve chunking, add faithfulness checks.

3. **How do you handle multi-modal data (tables, images)?**
   → Multi-modal embeddings (CLIP), table parsing to text/markdown, separate retrieval pipelines per modality

4. **Vector search vs. keyword search — when do you use which?**
   → Vector for semantic/conceptual similarity, keyword for exact terms/IDs/codes. Best: hybrid with RRF.

5. **How do you keep RAG up to date?**
   → Incremental indexing, document versioning, TTL on chunks, change detection pipelines

6. **How do you handle conflicting information across documents?**
   → Timestamp-based priority, source authority ranking, present multiple perspectives with citations

7. **Design a RAG system for [X] — walk me through it.**
   → Data ingestion → Chunking strategy → Embedding selection → Vector DB → Retrieval pipeline → Re-ranking → Generation → Evaluation → Monitoring

---

## 8. Key Papers & References

- **RAG Original**: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., 2020)
- **Self-RAG**: "Self-RAG: Learning to Retrieve, Generate, and Critique" (Asai et al., 2023)
- **CRAG**: "Corrective Retrieval Augmented Generation" (Yan et al., 2024)
- **GraphRAG**: Microsoft Research (2024)
- **Contextual Retrieval**: Anthropic blog (2024)
- **ColBERT**: "ColBERT: Efficient and Effective Passage Search" (Khattab & Zaharia, 2020)
- **HyDE**: "Precise Zero-Shot Dense Retrieval without Relevance Labels" (Gao et al., 2022)
- **RAGAS**: "RAGAS: Automated Evaluation of Retrieval Augmented Generation" (Es et al., 2023)
