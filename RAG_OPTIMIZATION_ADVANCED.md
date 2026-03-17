# RAG Optimization — Advanced Techniques for Interviews

---

## 1. Retrieval Optimization

### 1.1 Embedding Model Selection

| Model | Dimensions | Context | Strengths |
|-------|-----------|---------|-----------|
| OpenAI `text-embedding-3-large` | 3072 (or truncated) | 8191 tokens | General purpose, strong |
| OpenAI `text-embedding-3-small` | 1536 | 8191 tokens | Cost-effective |
| Cohere `embed-v3` | 1024 | 512 tokens | Multilingual, compression |
| BGE-large-en-v1.5 | 1024 | 512 tokens | Open source, self-hosted |
| E5-mistral-7b-instruct | 4096 | 32K tokens | Long context, instruction-tuned |
| Voyage-3 | 1024 | 32K tokens | Code + text, high quality |
| Amazon Titan Embed v2 | 1024 | 8192 tokens | AWS native, Bedrock |

**Interview tip:** Check MTEB leaderboard for latest benchmarks. Model choice depends on:
- Domain (code, legal, medical, general)
- Language requirements
- Latency/cost constraints
- Self-hosted vs API

### 1.2 Fine-tuning Embeddings

```
Problem: Generic embeddings don't understand domain-specific similarity

Solution: Fine-tune on your domain data

Training data format (contrastive learning):
  (query, positive_passage, negative_passage)

Example:
  query: "heart attack symptoms"
  positive: "Myocardial infarction presents with chest pain, dyspnea..."
  negative: "The heart is a muscular organ that pumps blood..." (related but not relevant)
```

**Methods:**
- **Supervised fine-tuning** — need labeled pairs (query → relevant doc)
- **Synthetic data** — use LLM to generate query-doc pairs from your corpus
- **Hard negative mining** — find docs that are similar but NOT relevant (most impactful)
- **Matryoshka embeddings** — train to be useful at multiple dimensions (truncate without retraining)

### 1.3 Indexing Strategies

| Strategy | How | When |
|----------|-----|------|
| **Flat (brute force)** | Compare against all vectors | Small datasets (<100K) |
| **IVF (Inverted File)** | Cluster vectors, search only nearby clusters | Medium (100K-10M) |
| **HNSW (Hierarchical NSW)** | Graph-based, navigable layers | Best recall/speed trade-off |
| **PQ (Product Quantization)** | Compress vectors into codes | Memory constrained |
| **IVF-PQ** | Cluster + compress | Large scale (>10M) |
| **ScaNN** | Google's optimized ANN | High throughput needed |

```
Trade-off triangle:
        Recall
       /      \
      /        \
   Speed ──── Memory

HNSW: best recall + speed, worst memory
IVF-PQ: best memory, decent speed, lower recall
Flat: perfect recall, worst speed
```

### 1.4 Hybrid Search with Reciprocal Rank Fusion

```python
def reciprocal_rank_fusion(results_list, k=60):
    """
    Combine rankings from multiple retrievers.

    results_list: list of ranked doc lists from different retrievers
    k: constant (default 60) — controls how much lower ranks contribute
    """
    fused_scores = {}
    for results in results_list:
        for rank, doc in enumerate(results):
            if doc.id not in fused_scores:
                fused_scores[doc.id] = 0
            fused_scores[doc.id] += 1 / (k + rank + 1)

    return sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)

# Example
dense_results = vector_search(query, top_k=100)   # semantic
sparse_results = bm25_search(query, top_k=100)    # keyword

final_ranking = reciprocal_rank_fusion([dense_results, sparse_results])
```

**Why RRF works:**
- Doesn't need score normalization (different retrievers have different score scales)
- Simple, effective, no training needed
- Robust to outliers in either retriever

### 1.5 Contextual Retrieval (Anthropic's Technique)

```
Problem: Chunks lose context when separated from document

Standard chunk:
  "Revenue increased 15% year over year."
  → 15% of WHAT? Which year? Which company?

Contextual chunk (prepend document context):
  "[From Acme Corp 2024 Annual Report, Financial Results section]
   Revenue increased 15% year over year."
  → Now the embedding captures the full meaning
```

**Implementation:**
1. For each chunk, use LLM to generate a contextual prefix
2. Prefix = document title + section + key context needed to understand the chunk
3. Embed the prefixed chunk
4. 35% improvement in retrieval failure rate (Anthropic's benchmark)

### 1.6 Multi-Representation Indexing

```
For each document, store MULTIPLE embeddings:

Document ──┬── Summary embedding     (for broad queries)
            ├── Full text embedding   (for detailed queries)
            ├── Generated Q&A pairs   (for question-like queries)
            └── Entity embedding      (for entity-focused queries)

Query → search ALL representations → merge results
```

- Different query types match different representations
- "What is X?" matches Q&A pairs best
- "Summarize the document about X" matches summary best

---

## 2. Chunking Optimization

### 2.1 Semantic Chunking

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

# Groups consecutive sentences by embedding similarity
chunker = SemanticChunker(
    OpenAIEmbeddings(),
    breakpoint_threshold_type="percentile",  # or "standard_deviation", "interquartile"
    breakpoint_threshold_amount=95            # split when similarity drops below 95th percentile
)

chunks = chunker.split_text(document_text)
```

**How it works:**
1. Embed each sentence
2. Compute cosine similarity between consecutive sentences
3. When similarity drops significantly → chunk boundary
4. Result: chunks align with topic boundaries, not arbitrary token counts

### 2.2 Parent-Child (Small-to-Big) Retrieval

```
┌──────────────────────────────────────────────┐
│              Parent Chunk (2000 tokens)        │  ← RETURNED to LLM
│                                                │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐    │
│  │  Child 1  │  │  Child 2  │  │  Child 3  │  │  ← SEARCHED against
│  │ (200 tok) │  │ (200 tok) │  │ (200 tok) │  │
│  └──────────┘  └──────────┘  └──────────┘    │
└──────────────────────────────────────────────┘

Search: small chunks (precise matching)
Return: parent chunks (full context)
```

- Best of both worlds: precise retrieval + rich context
- Store parent-child mapping in metadata
- LangChain: `ParentDocumentRetriever`

### 2.3 Proposition-Based Chunking

```
Original text:
  "The Eiffel Tower, located in Paris, was built in 1889 for the World's Fair.
   It stands 330 meters tall and is made of iron."

Extracted propositions:
  1. "The Eiffel Tower is located in Paris."
  2. "The Eiffel Tower was built in 1889."
  3. "The Eiffel Tower was built for the World's Fair."
  4. "The Eiffel Tower stands 330 meters tall."
  5. "The Eiffel Tower is made of iron."

Each proposition → embedded separately → precise retrieval
```

- Atomic, self-contained facts
- Highest retrieval precision
- Expensive (needs LLM to extract propositions)
- Store link back to original passage for context

### 2.4 Late Chunking

```
Traditional:  chunk first → embed each chunk independently
Late chunking: embed full document → chunk the embeddings

Document → Full model forward pass (captures cross-chunk attention)
        → Split resulting token embeddings into chunks
        → Pool each chunk's token embeddings into chunk embedding

Result: each chunk embedding is CONTEXT-AWARE of the full document
```

- Preserves cross-chunk information in embeddings
- Requires models that support long context (e.g., jina-embeddings-v2)
- No information loss from chunking before embedding

---

## 3. Query Optimization

### 3.1 Query Rewriting

```python
REWRITE_PROMPT = """
Given the user's query, rewrite it to be more specific and search-friendly.
Remove ambiguity, expand abbreviations, and add relevant context.

Original query: {query}
Chat history: {history}

Rewritten query:
"""

# "What's the limit?" → "What is the API rate limit for the REST endpoint?"
# "How do I fix it?" → "How do I fix the authentication error in the OAuth flow?"
```

### 3.2 HyDE (Hypothetical Document Embedding)

```python
HYDE_PROMPT = """
Write a short passage that would answer the following question.
It doesn't need to be factually correct — just plausible and detailed.

Question: {query}

Hypothetical answer:
"""

# 1. Generate hypothetical answer
hypothetical = llm.invoke(HYDE_PROMPT.format(query=query))

# 2. Embed the hypothetical answer (not the query!)
hyde_embedding = embed(hypothetical)

# 3. Search with the hypothetical embedding
results = vector_store.similarity_search_by_vector(hyde_embedding, k=10)
```

**Why it works:**
- Queries are short → sparse embeddings
- Documents are long → dense embeddings
- HyDE creates a document-like embedding from a query
- Bridges the query-document embedding gap

**When it fails:**
- Very specific factual lookups (names, IDs)
- When the hypothetical answer is completely wrong direction

### 3.3 Sub-Query Decomposition

```
Complex query: "Compare the pricing, features, and support options of AWS and GCP"

Decomposed:
  Q1: "What is AWS pricing model and cost structure?"
  Q2: "What are the key features of AWS cloud services?"
  Q3: "What support options does AWS offer?"
  Q4: "What is GCP pricing model and cost structure?"
  Q5: "What are the key features of GCP cloud services?"
  Q6: "What support options does GCP offer?"

Each sub-query → independent retrieval → merge all contexts → LLM synthesizes
```

### 3.4 Step-Back Prompting

```
Original: "Why did revenue drop in Q3 2024?"

Step-back: "What were the key financial trends and events for the company in 2024?"

→ Broader retrieval catches more relevant context
→ Then use both broad + specific context for final answer
```

### 3.5 Query Routing

```python
ROUTER_PROMPT = """
Classify the query into one of these categories:
- FACTUAL: simple fact lookup (use vector search)
- ANALYTICAL: needs reasoning across docs (use multi-hop RAG)
- TEMPORAL: needs recent/time-specific info (use web search + RAG)
- CONVERSATIONAL: small talk, no retrieval needed (direct LLM)

Query: {query}
Category:
"""

# Route to different pipelines based on query type
if category == "FACTUAL":
    return simple_rag(query)
elif category == "ANALYTICAL":
    return multi_hop_rag(query)
elif category == "TEMPORAL":
    return web_augmented_rag(query)
else:
    return llm.invoke(query)
```

---

## 4. Generation Optimization

### 4.1 Prompt Engineering for RAG

```python
# Bad prompt (common mistake)
BAD_PROMPT = """
Answer the question based on the context.
Context: {context}
Question: {question}
"""

# Good prompt (production-grade)
GOOD_PROMPT = """
You are an expert assistant. Answer the user's question using ONLY the provided context.

Rules:
- If the context doesn't contain enough information, say "I don't have enough information to answer this."
- Do NOT make up facts or use knowledge outside the provided context.
- Cite your sources using [1], [2] etc. referring to the context passages.
- Be concise and direct.

Context:
[1] {context_1}
[2] {context_2}
[3] {context_3}

Question: {question}

Answer:
"""
```

**Key principles:**
- Explicitly instruct to ONLY use provided context
- Add a refusal instruction for insufficient context
- Number sources and require citations
- Keep instructions concise but specific

### 4.2 Context Window Management

```
Problem: Too many retrieved chunks → exceeds context window or dilutes quality

Strategies:
1. Re-rank and take top-K only
2. Contextual compression (extract relevant sentences)
3. Map-reduce: summarize each chunk → combine summaries → answer
4. Stuffing order: most relevant first or last (due to lost-in-the-middle effect)
```

**Lost-in-the-Middle Effect:**
```
LLMs pay most attention to:
  ████████░░░░░░░░░░░░░████████
  ^beginning            ^end

Put most relevant docs at START or END of context, not middle.
```

### 4.3 Citation & Attribution

```python
CITATION_PROMPT = """
Answer using the provided sources. Every factual claim must have a citation.

Sources:
[1] {source_1}
[2] {source_2}

Question: {question}

Provide your answer with inline citations like [1], [2]. After the answer,
list which source IDs you used.
"""

# Post-processing: verify cited sources actually support the claims
def verify_citations(answer, sources):
    # Extract citation markers [N] from answer
    # For each cited source, verify the claim is actually in that source
    # Flag unsupported citations
    pass
```

### 4.4 Structured Output

```python
from pydantic import BaseModel
from typing import List

class RAGResponse(BaseModel):
    answer: str
    confidence: float  # 0-1
    sources: List[dict]  # [{id, title, relevance_score}]
    follow_up_questions: List[str]

# Force LLM to output structured format
# Using instructor, OpenAI function calling, or Anthropic tool use
```

---

## 5. Advanced Architecture Patterns

### 5.1 RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval)

```
Level 3:  [Global Summary]
              │
Level 2:  [Section A Summary]  [Section B Summary]
              │                     │
Level 1:  [Chunk1] [Chunk2]    [Chunk3] [Chunk4]

Build bottom-up:
1. Embed + cluster leaf chunks
2. Summarize each cluster → create parent node
3. Repeat until single root summary
4. Search across ALL levels simultaneously
```

- Answers both specific AND broad questions
- Specific: "What's the API rate limit?" → matches Level 1 chunk
- Broad: "What does this product do?" → matches Level 2/3 summary

### 5.2 FLARE (Forward-Looking Active REtrieval)

```
Generate token by token:
  "The company was founded in [LOW CONFIDENCE] ..."

When confidence drops below threshold:
  → Pause generation
  → Use generated-so-far as query
  → Retrieve relevant docs
  → Continue generation with new context

Result: retrieval happens ONLY when the model is uncertain
```

- More efficient than always retrieving
- Reduces hallucination at point of uncertainty
- Dynamic, adaptive retrieval during generation

### 5.3 Self-RAG

```
Input query → LLM decides:

[Retrieve] token → Should I retrieve? YES/NO
  If YES → retrieve documents

[IsRel] token → Is this passage relevant? RELEVANT/IRRELEVANT
  Filter out irrelevant passages

[IsSup] token → Is my response supported? FULLY/PARTIALLY/NO
  Self-check groundedness

[IsUse] token → Is my response useful? Score 1-5
  Quality gate

Only output responses that pass ALL checks
```

### 5.4 CRAG (Corrective RAG)

```python
def corrective_rag(query):
    # 1. Retrieve
    docs = retriever.search(query, k=10)

    # 2. Grade relevance of each doc
    graded = []
    for doc in docs:
        score = relevance_grader(query, doc)  # LLM judges relevance
        graded.append((doc, score))

    # 3. Decision logic
    relevant_docs = [d for d, s in graded if s == "RELEVANT"]

    if len(relevant_docs) >= threshold:
        # CORRECT — use retrieved docs
        context = relevant_docs
    elif len(relevant_docs) > 0:
        # AMBIGUOUS — refine and supplement
        refined_query = query_rewriter(query)
        extra_docs = web_search(refined_query)  # fallback
        context = relevant_docs + extra_docs
    else:
        # INCORRECT — retrieval failed, fallback
        context = web_search(query)  # or return "I don't know"

    # 4. Knowledge refinement — extract only relevant parts
    refined_context = knowledge_refiner(query, context)

    # 5. Generate
    return llm.generate(query, refined_context)
```

### 5.5 Agentic RAG (Tool-Using)

```python
from langchain.agents import create_tool_calling_agent

tools = [
    vector_search_tool,      # search internal docs
    sql_query_tool,          # query structured data
    web_search_tool,         # search the internet
    calculator_tool,         # do math
    api_call_tool,           # call external APIs
]

agent = create_tool_calling_agent(llm, tools, prompt)

# Agent autonomously decides:
# 1. Which tool(s) to use
# 2. What queries to make
# 3. Whether to iterate (search again with refined query)
# 4. When it has enough info to answer
```

---

## 6. Performance Optimization

### 6.1 Caching

```
┌──────────┐     ┌───────────────┐     ┌──────────────┐
│  Query    │────▶│ Semantic Cache │────▶│ Cache Hit?   │
│           │     │ (embed query,  │     │              │
│           │     │  find similar)  │     │  YES → return│
│           │     └───────────────┘     │  NO → RAG    │
│           │                           └──────────────┘
└──────────┘

Layers:
1. Exact query cache (Redis) — fast, narrow
2. Semantic cache (GPTCache) — embed query, find similar cached queries
3. Retrieval cache — cache (query → retrieved docs) mapping
4. LLM response cache — cache (prompt hash → response)
```

### 6.2 Streaming

```python
# Stream LLM response while retrieval happens
async def stream_rag(query):
    # Retrieval (not streamable, wait for it)
    docs = await retriever.asearch(query)

    # Generation (stream tokens to user)
    async for chunk in llm.astream(prompt.format(context=docs, query=query)):
        yield chunk
```

### 6.3 Async / Parallel Retrieval

```python
import asyncio

async def parallel_retrieval(query, sub_queries):
    tasks = [
        vector_store.asearch(sq, k=5)
        for sq in sub_queries
    ]
    # All retrievals happen simultaneously
    results = await asyncio.gather(*tasks)
    return merge_and_deduplicate(results)
```

### 6.4 Quantization & Dimensionality Reduction

```
Full embeddings:    1536 dims × float32 = 6KB per vector
Quantized:          1536 dims × int8    = 1.5KB per vector (4x smaller)
Reduced + quantized: 512 dims × int8    = 0.5KB per vector (12x smaller)

Methods:
- Matryoshka embeddings: truncate dimensions (trained to work at lower dims)
- PCA: reduce dimensions post-hoc
- Binary quantization: 1 bit per dimension (fastest, lowest quality)
- Scalar quantization: int8 (good balance)
```

### 6.5 Batch Processing for Ingestion

```python
# Bad: embed one at a time
for chunk in chunks:
    embedding = embed(chunk)  # API call per chunk — slow!

# Good: batch embed
BATCH_SIZE = 100
for i in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[i:i+BATCH_SIZE]
    embeddings = embed(batch)  # single API call for 100 chunks
```

---

## 7. Common Failure Modes & Fixes

| Problem | Symptom | Fix |
|---------|---------|-----|
| **Retrieval misses** | Right docs exist but not retrieved | Hybrid search, better embeddings, contextual retrieval |
| **Hallucination** | Answer has facts not in context | Stricter prompt, faithfulness checks, Self-RAG |
| **Lost in the middle** | Answer ignores mid-context docs | Reorder docs (most relevant first/last), reduce K |
| **Stale data** | Answers use outdated information | Incremental indexing, TTL, versioning |
| **Latency** | Slow response times | Caching, smaller model, async retrieval, quantization |
| **Context overflow** | Too many chunks for LLM window | Re-rank aggressively, contextual compression, map-reduce |
| **Multi-hop failure** | Can't connect info across docs | Iterative retrieval, Graph RAG, sub-query decomposition |
| **Ambiguous queries** | Retriever returns mixed results | Query rewriting, clarification prompts, routing |
| **Embedding drift** | New data doesn't match old embeddings | Re-embed periodically, monitor embedding distribution |
| **Chunking artifacts** | Relevant info split across chunks | Overlap, parent-child, semantic chunking |

---

## 8. Optimization Decision Tree

```
Low faithfulness?
├── Retrieved docs relevant?
│   ├── YES → Generation problem → stricter prompt, add citations, Self-RAG
│   └── NO  → Retrieval problem → see below
│
Low retrieval quality?
├── Try hybrid search (dense + BM25)
├── Try re-ranking (cross-encoder)
├── Try better chunking (semantic, parent-child)
├── Try contextual retrieval (add doc context to chunks)
├── Try fine-tuning embeddings
└── Try query rewriting / HyDE

High latency?
├── Add caching (semantic cache)
├── Reduce top-K
├── Use smaller embedding model
├── Quantize vectors
├── Async/parallel retrieval
└── Stream LLM output

Scaling issues?
├── HNSW → IVF-PQ indexing
├── Shard vector store
├── Quantize embeddings
└── Add read replicas
```

---

## 9. Interview Questions — Optimization

1. **Your RAG system retrieves relevant docs but still hallucinates. What do you do?**
   → Prompt engineering (stricter grounding instructions), add faithfulness checks, use Self-RAG or CRAG pattern, post-generation verification, reduce temperature, add citation requirements.

2. **How would you optimize RAG latency from 5s to under 1s?**
   → Semantic caching, reduce top-K, smaller/faster embedding model, quantized vectors, HNSW index, stream LLM output, async parallel retrieval, pre-compute common queries.

3. **Explain the trade-offs between small and large chunks.**
   → Small: precise retrieval but loses context, may need more chunks. Large: more context per chunk but less precise matching, may include irrelevant text. Solution: parent-child (search small, return large).

4. **When would you use Graph RAG over standard vector RAG?**
   → When questions involve relationships between entities ("Who reports to the CEO?"), multi-hop reasoning ("How are A and B connected?"), or global summarization ("What are the main themes?"). Standard vector RAG for direct factual QA.

5. **How do you handle documents that change frequently?**
   → Incremental indexing (only re-embed changed docs), document versioning with timestamps, TTL-based expiry, change detection webhooks, periodic re-indexing jobs.

6. **Your embedding model is great for English but poor for your domain jargon. Options?**
   → Fine-tune embeddings on domain data (contrastive learning with hard negatives), try domain-specific models, use hybrid search (BM25 catches exact terms), contextual retrieval (adds domain context to chunks).

7. **Design an evaluation pipeline for a production RAG system.**
   → Offline: curated test set + RAGAS metrics + CI/CD gates. Online: log all interactions, sample for LLM-as-judge scoring, user feedback (thumbs up/down), track metrics over time, alert on degradation, periodic human review of low-scoring answers.

8. **What is the "lost in the middle" problem and how do you solve it?**
   → LLMs attend more to beginning and end of context, ignoring middle content. Fix: put most relevant docs first or last, reduce total context (aggressive re-ranking), use map-reduce (process each doc separately then combine), or use models trained to handle long context better.
