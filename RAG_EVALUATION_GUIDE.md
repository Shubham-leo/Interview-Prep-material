# RAG Evaluation — Complete Interview Guide

---

## 1. Why Evaluation Matters

```
Without evaluation, you're flying blind:
- Is the retriever fetching relevant documents?
- Is the LLM grounding answers in context or hallucinating?
- Did that chunking change actually improve quality?
- Are users getting correct answers?
```

**Key Principle:** Evaluate retrieval and generation SEPARATELY — a bad answer could be a retrieval problem OR a generation problem.

---

## 2. The RAG Triad (Core Framework)

```
                    ┌─────────────┐
                    │   Query     │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              ▼                         ▼
     ┌────────────────┐       ┌────────────────┐
     │   Context      │       │   Answer       │
     │   Relevance    │       │   Relevance    │
     │                │       │                │
     │ "Are retrieved │       │ "Does answer   │
     │  docs relevant │       │  address the   │
     │  to query?"    │       │  query?"       │
     └───────┬────────┘       └────────────────┘
             │
             ▼
     ┌────────────────┐
     │  Groundedness / │
     │  Faithfulness   │
     │                 │
     │ "Is answer      │
     │  supported by   │
     │  retrieved       │
     │  context?"      │
     └─────────────────┘
```

| Metric | Inputs | Measures | Failure Mode |
|--------|--------|----------|-------------|
| **Context Relevance** | query, retrieved docs | Is retriever pulling the right docs? | Irrelevant docs → LLM confused or ignores context |
| **Faithfulness / Groundedness** | answer, retrieved docs | Is answer backed by evidence? | Hallucination — LLM makes things up |
| **Answer Relevance** | query, answer | Does answer address what was asked? | Off-topic, partial, or generic answers |

---

## 3. Retrieval Metrics (Component-Level)

### 3.1 Precision & Recall

```
Retrieved:  [D1✓, D2✗, D3✓, D4✗, D5✓]     (✓ = relevant, ✗ = irrelevant)
All relevant: [D1, D3, D5, D7, D9]

Precision@5 = 3 relevant / 5 retrieved = 0.6
Recall@5    = 3 retrieved relevant / 5 total relevant = 0.6
```

- **Precision@K** — of the K docs retrieved, how many are relevant?
- **Recall@K** — of all relevant docs, how many did we retrieve?
- **Trade-off:** increasing K improves recall but may hurt precision

### 3.2 Mean Reciprocal Rank (MRR)

```
Query 1: first relevant at rank 3 → 1/3
Query 2: first relevant at rank 1 → 1/1
Query 3: first relevant at rank 2 → 1/2

MRR = (1/3 + 1/1 + 1/2) / 3 = 0.611
```

- How quickly do we find the FIRST relevant result?
- Great for single-answer questions (factoid QA)

### 3.3 NDCG (Normalized Discounted Cumulative Gain)

```
Relevance scores:  [3, 0, 2, 1, 0]  (graded: 0=irrelevant, 3=highly relevant)

DCG@5  = 3/log₂(2) + 0/log₂(3) + 2/log₂(4) + 1/log₂(5) + 0/log₂(6)
       = 3.0 + 0 + 1.0 + 0.43 + 0 = 4.43

Ideal: [3, 2, 1, 0, 0]
IDCG@5 = 3.0 + 1.26 + 0.5 + 0 + 0 = 4.76

NDCG@5 = DCG / IDCG = 4.43 / 4.76 = 0.93
```

- Accounts for ranking quality AND relevance grades
- Higher-ranked relevant docs contribute more
- Best metric when relevance is graded (not binary)

### 3.4 MAP (Mean Average Precision)

```
Retrieved:  [✓, ✗, ✓, ✗, ✓]

Precision at each relevant position:
  Pos 1: 1/1 = 1.0
  Pos 3: 2/3 = 0.67
  Pos 5: 3/5 = 0.6

AP = (1.0 + 0.67 + 0.6) / 3 = 0.76

MAP = average of AP across all queries
```

- Rewards systems that rank relevant docs higher
- Good for binary relevance (relevant or not)

### 3.5 Hit Rate (Recall@1)

```
Did the top-K results contain AT LEAST ONE relevant document?

Hit Rate = queries with ≥1 relevant doc in top-K / total queries
```

- Simplest metric — useful as a baseline sanity check

### Summary Table

| Metric | Type | Best For | Needs Labels? |
|--------|------|----------|---------------|
| Precision@K | Binary | Measuring noise in results | Yes |
| Recall@K | Binary | Measuring coverage | Yes |
| MRR | Binary | Single-answer QA | Yes |
| NDCG@K | Graded | Ranked relevance quality | Yes (graded) |
| MAP | Binary | Overall ranking quality | Yes |
| Hit Rate | Binary | Quick sanity check | Yes |

---

## 4. Generation Metrics (Component-Level)

### 4.1 Faithfulness (Groundedness)

```
Answer: "The Eiffel Tower is 330m tall and was built in 1889 by Gustave Eiffel.
         It attracts 7 million visitors annually."

Context: "The Eiffel Tower, built in 1889 by Gustave Eiffel, stands 330 meters tall."

Claims in answer:
  1. Eiffel Tower is 330m tall ✓ (supported)
  2. Built in 1889 ✓ (supported)
  3. By Gustave Eiffel ✓ (supported)
  4. Attracts 7 million visitors ✗ (NOT in context — hallucination!)

Faithfulness = 3 supported / 4 total claims = 0.75
```

**How LLM-as-judge evaluates:**
1. Extract all claims/statements from the answer
2. For each claim, check if it can be inferred from the retrieved context
3. Score = supported claims / total claims

### 4.2 Answer Relevance

```
Query: "What is the capital of France?"

Answer A: "The capital of France is Paris." → High relevance
Answer B: "France is a country in Europe." → Low relevance (true but doesn't answer)
Answer C: "Paris is the capital of France. It is also known for the Eiffel Tower,
           the Louvre, French cuisine..." → Medium (answers but adds unnecessary info)
```

**How evaluated:**
- LLM generates N hypothetical questions from the answer
- Measure semantic similarity between generated questions and original query
- High similarity = answer is addressing what was asked

### 4.3 Correctness

```
Ground Truth: "Paris"
Generated:    "The capital of France is Paris"

- Semantic similarity: high ✓
- Factual overlap: "Paris" present ✓
- Contradictions: none ✓

Correctness Score: 0.95
```

- Requires ground truth labels
- Combines semantic similarity + factual overlap
- Most expensive to create evaluation dataset for

### 4.4 Toxicity / Safety

- Does the answer contain harmful, biased, or inappropriate content?
- Important for production but less common in RAG-specific interviews

---

## 5. Evaluation Frameworks

### 5.1 RAGAS (Most Popular)

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    context_entity_recall,
    answer_correctness
)
from datasets import Dataset

# Evaluation dataset
eval_data = {
    "question": ["What is RAG?", ...],
    "answer": ["RAG is...", ...],           # generated answers
    "contexts": [["doc1", "doc2"], ...],     # retrieved contexts
    "ground_truth": ["RAG stands for...", ...]  # human labels (for recall/correctness)
}

dataset = Dataset.from_dict(eval_data)

result = evaluate(
    dataset,
    metrics=[
        faithfulness,         # is answer grounded in context?
        answer_relevancy,     # does answer address the query?
        context_precision,    # are retrieved docs relevant? (ranked)
        context_recall,       # did we retrieve all needed info?
        answer_correctness    # does answer match ground truth?
    ]
)

print(result)
# {'faithfulness': 0.85, 'answer_relevancy': 0.92, 'context_precision': 0.78, ...}
```

**Key RAGAS Metrics:**

| Metric | Needs Ground Truth? | What It Measures |
|--------|-------------------|-----------------|
| faithfulness | No | Claims supported by context |
| answer_relevancy | No | Answer addresses the query |
| context_precision | Yes | Relevant docs ranked higher |
| context_recall | Yes | All needed info was retrieved |
| context_entity_recall | Yes | Key entities were retrieved |
| answer_correctness | Yes | Answer matches ground truth |
| answer_similarity | Yes | Semantic similarity to ground truth |

### 5.2 TruLens

```python
from trulens_eval import TruChain, Feedback, Tru
from trulens_eval.feedback.provider import OpenAI

tru = Tru()
provider = OpenAI()

# Define feedback functions
f_groundedness = Feedback(provider.groundedness_measure_with_cot_reasons) \
    .on(context) \
    .on_output()

f_relevance = Feedback(provider.relevance) \
    .on_input() \
    .on_output()

f_context_relevance = Feedback(provider.qs_relevance) \
    .on_input() \
    .on(context)

# Wrap your chain
tru_chain = TruChain(
    rag_chain,
    feedbacks=[f_groundedness, f_relevance, f_context_relevance]
)

# Run and see dashboard
with tru_chain as recording:
    response = rag_chain.invoke("What is RAG?")

tru.run_dashboard()  # launches web UI
```

- Real-time monitoring dashboard
- Traces every step of RAG pipeline
- Great for debugging which component failed

### 5.3 DeepEval

```python
from deepeval import evaluate
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input="What is RAG?",
    actual_output="RAG is retrieval augmented generation...",
    retrieval_context=["RAG combines retrieval with generation..."]
)

faithfulness = FaithfulnessMetric(threshold=0.7)
relevancy = AnswerRelevancyMetric(threshold=0.7)

evaluate([test_case], [faithfulness, relevancy])
```

- Pytest-like interface
- CI/CD friendly (fails tests if metrics below threshold)
- Good for regression testing

### 5.4 LLM-as-Judge (Custom)

```python
JUDGE_PROMPT = """
You are evaluating a RAG system. Given the query, retrieved context, and generated answer,
score the following on a scale of 1-5:

1. Relevance: Does the answer address the query?
2. Faithfulness: Is every claim in the answer supported by the context?
3. Completeness: Does the answer cover all aspects of the query?

Query: {query}
Context: {context}
Answer: {answer}

Respond with JSON: {{"relevance": X, "faithfulness": X, "completeness": X, "reasoning": "..."}}
"""

# Use a strong model (GPT-4, Claude) as the judge
# Run on your evaluation dataset
# Track scores over time
```

- Flexible, customizable criteria
- No framework dependency
- Common in production systems

---

## 6. Building an Evaluation Dataset

### Approaches:

| Method | Effort | Quality | Best For |
|--------|--------|---------|----------|
| **Manual curation** | High | Highest | Gold standard, small set (50-200) |
| **Synthetic generation** | Low | Medium | Bootstrap, large coverage |
| **User feedback logs** | Medium | High | Production improvement |
| **Domain expert review** | High | Highest | Critical/regulated domains |

### Synthetic Test Set Generation (RAGAS)

```python
from ragas.testset.generator import TestsetGenerator
from ragas.testset.evolutions import simple, reasoning, multi_context
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

generator = TestsetGenerator.from_langchain(
    generator_llm=ChatOpenAI(model="gpt-4"),
    critic_llm=ChatOpenAI(model="gpt-4"),
    embeddings=OpenAIEmbeddings()
)

testset = generator.generate_with_langchain_docs(
    documents,
    test_size=50,
    distributions={
        simple: 0.4,        # straightforward factual questions
        reasoning: 0.3,     # requires inference across info
        multi_context: 0.3  # needs multiple docs to answer
    }
)

test_df = testset.to_pandas()
# Columns: question, ground_truth, contexts, evolution_type
```

### What a good eval dataset looks like:

```
| question                          | ground_truth              | type          |
|-----------------------------------|---------------------------|---------------|
| What is the return policy?        | 30-day full refund...     | simple        |
| Compare Plan A vs Plan B pricing  | Plan A costs... Plan B... | multi_context |
| Why was the feature deprecated?   | Due to security...        | reasoning     |
| What's the API rate limit?        | 1000 req/min for...       | simple        |
```

---

## 7. End-to-End Evaluation Pipeline

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Eval Dataset │────▶│  Run RAG     │────▶│  Compute     │
│  (questions + │     │  Pipeline    │     │  Metrics     │
│   ground truth)│     │  (retrieve + │     │  (RAGAS/     │
│               │     │   generate)  │     │   custom)    │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
                                                  ▼
                                          ┌──────────────┐
                                          │  Compare     │
                                          │  Against     │
                                          │  Baseline    │
                                          │              │
                                          │  ΔFaithful?  │
                                          │  ΔRelevance? │
                                          │  ΔRecall?    │
                                          └──────────────┘
```

**In CI/CD:**
```yaml
# Run eval on every PR that touches RAG pipeline
- name: Run RAG Evaluation
  run: |
    python eval/run_eval.py --dataset eval/test_set.json
    # Fails if faithfulness < 0.8 or context_recall < 0.7
```

---

## 8. Interview Questions — Evaluation

1. **How do you evaluate a RAG system without ground truth labels?**
   → Use reference-free metrics: faithfulness (is answer grounded?), answer relevance (does it address query?), context relevance (are docs useful?). All computable with LLM-as-judge, no labels needed.

2. **Your RAG system has low faithfulness scores. How do you debug?**
   → Check if: (a) retrieved docs are irrelevant → retriever problem, (b) docs are relevant but answer ignores them → prompt/LLM problem, (c) answer extrapolates beyond context → add "only answer from context" instruction, stricter prompting.

3. **How do you evaluate retrieval separately from generation?**
   → Retrieval: precision@K, recall@K, MRR, NDCG against labeled relevant docs. Generation: faithfulness, correctness against ground truth answers. Isolate to find which component to fix.

4. **What's the difference between faithfulness and correctness?**
   → Faithfulness = answer supported by retrieved context (can be faithful but wrong if context is wrong). Correctness = answer matches ground truth (the actual right answer). You can be faithful to bad context.

5. **How would you set up continuous evaluation in production?**
   → Log all queries + retrieved docs + answers. Sample and run LLM-as-judge metrics daily. Track trends. Collect user feedback (thumbs up/down). Flag low-scoring answers for human review. Alert on metric drops.

6. **RAGAS vs TruLens vs custom — when do you pick which?**
   → RAGAS: batch evaluation, benchmarking, CI/CD gates. TruLens: real-time monitoring, debugging with traces. Custom LLM-as-judge: domain-specific criteria, full control, no vendor lock-in.
