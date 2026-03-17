# Multi-Agent Workflows — Interview Guide

---

## 1. What Are Multi-Agent Systems?

```
Single Agent:  User → One LLM (does everything) → Response

Multi-Agent:   User → Orchestrator Agent
                        ├── Research Agent (searches docs)
                        ├── Analysis Agent (reasons over data)
                        ├── Code Agent (writes/runs code)
                        └── Critic Agent (validates output)
                      → Combined Response
```

**Why multi-agent over single agent?**
- **Separation of concerns** — each agent specializes in one task
- **Better reasoning** — smaller focused prompts > one mega-prompt
- **Parallel execution** — independent agents run simultaneously
- **Modularity** — swap/upgrade agents independently
- **Reliability** — critic/verifier agents catch errors

---

## 2. Core Architecture Patterns

### 2.1 Sequential (Pipeline / Chain)

```
Agent A → Agent B → Agent C → Final Output

Example: Research Pipeline
  [Query Planner] → [Retriever Agent] → [Synthesizer Agent] → [Citation Agent]
       ↓                  ↓                    ↓                    ↓
  Break into          Fetch docs          Combine into         Add sources
  sub-queries         for each            coherent answer      & verify
```

- Simplest pattern — each agent's output feeds the next
- Good when tasks are naturally sequential
- Downside: latency stacks, single point of failure at each step

### 2.2 Parallel (Fan-Out / Fan-In)

```
                 ┌── Agent A (search DB1) ──┐
                 │                           │
Query → Router ──┼── Agent B (search DB2) ──┼── Aggregator → Response
                 │                           │
                 └── Agent C (web search) ───┘
```

- Independent tasks run simultaneously
- Aggregator merges results
- Great for multi-source retrieval, comparison tasks
- Latency = max(agent latencies) instead of sum

### 2.3 Hierarchical (Manager-Worker)

```
                    ┌─────────────┐
                    │  Manager /  │
                    │ Orchestrator│
                    └──────┬──────┘
                           │ delegates
              ┌────────────┼────────────┐
              ▼            ▼            ▼
         ┌─────────┐ ┌─────────┐ ┌─────────┐
         │ Worker 1 │ │ Worker 2 │ │ Worker 3 │
         │ (Search) │ │ (Analyze)│ │ (Draft)  │
         └─────────┘ └─────────┘ └─────────┘
              │            │            │
              └────────────┼────────────┘
                           ▼
                    ┌─────────────┐
                    │  Manager    │
                    │  Synthesizes│
                    └─────────────┘
```

- Manager plans, delegates, synthesizes
- Workers are specialized and stateless
- Manager decides when task is complete
- Most common production pattern

### 2.4 Debate / Adversarial

```
┌──────────┐     ┌──────────┐
│ Agent A   │◄───▶│ Agent B   │
│ (Proposer)│     │ (Critic)  │
└──────────┘     └──────────┘
      │                │
      └───────┬────────┘
              ▼
        ┌──────────┐
        │  Judge    │
        │  Agent    │
        └──────────┘
```

- One agent proposes, another critiques
- Iterates until consensus or judge decides
- Improves quality through adversarial checking
- Use for: code review, fact verification, complex reasoning

### 2.5 Reflection / Self-Critique

```
Agent generates → Critic evaluates → Agent revises → Critic re-evaluates → ... → Done

Loop until:
  - Quality threshold met
  - Max iterations reached
  - Critic approves
```

- Single agent with a built-in feedback loop
- Simpler than multi-agent debate
- Effective for writing, code generation, analysis

### 2.6 Supervisor (LangGraph Pattern)

```
                    ┌──────────────┐
                    │  Supervisor  │
                    │  (Routes +   │
                    │   Decides)   │
                    └──────┬───────┘
                           │
            ┌──────────────┼──────────────┐
            ▼              ▼              ▼
      ┌──────────┐  ┌──────────┐  ┌──────────┐
      │ Agent A   │  │ Agent B   │  │ Agent C   │
      └──────────┘  └──────────┘  └──────────┘

Supervisor prompt:
  "Given the conversation so far, who should act next?
   Options: AgentA, AgentB, AgentC, FINISH"
```

- Supervisor is an LLM that routes dynamically
- More flexible than fixed pipelines
- Can call same agent multiple times
- Decides when to stop

### 2.7 Swarm (OpenAI Pattern)

```
Agent A is active
  → Decides to hand off to Agent B (with context)
    → Agent B is now active
      → Decides to hand off to Agent C
        → Agent C finishes → return to user

Key: agents HAND OFF control to each other (no central orchestrator)
```

- Decentralized — no supervisor
- Each agent decides who goes next
- Lightweight, good for conversational flows
- OpenAI Swarm framework popularized this

---

## 3. Frameworks & Tools

### 3.1 LangGraph (Most Popular for Production)

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator

# 1. Define shared state
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    next_agent: str
    final_answer: str

# 2. Define agent nodes
def research_agent(state: AgentState) -> AgentState:
    # Search docs, return findings
    result = llm.invoke(research_prompt + str(state["messages"]))
    return {"messages": [result], "next_agent": "analyzer"}

def analyzer_agent(state: AgentState) -> AgentState:
    # Analyze research findings
    result = llm.invoke(analysis_prompt + str(state["messages"]))
    return {"messages": [result], "next_agent": "writer"}

def writer_agent(state: AgentState) -> AgentState:
    # Write final answer
    result = llm.invoke(writer_prompt + str(state["messages"]))
    return {"messages": [result], "final_answer": result}

# 3. Define routing logic
def router(state: AgentState) -> str:
    if state.get("final_answer"):
        return END
    return state["next_agent"]

# 4. Build graph
graph = StateGraph(AgentState)
graph.add_node("researcher", research_agent)
graph.add_node("analyzer", analyzer_agent)
graph.add_node("writer", writer_agent)

graph.set_entry_point("researcher")
graph.add_conditional_edges("researcher", router)
graph.add_conditional_edges("analyzer", router)
graph.add_conditional_edges("writer", router)

app = graph.compile()
result = app.invoke({"messages": ["What are the key trends in AI?"]})
```

**LangGraph Key Concepts:**
- **State** — shared data passed between nodes (agents)
- **Nodes** — agents/functions that process state
- **Edges** — connections between nodes (conditional or fixed)
- **Checkpointing** — save/resume graph state (persistence)
- **Human-in-the-loop** — pause graph, wait for human input

### 3.2 CrewAI

```python
from crewai import Agent, Task, Crew

# Define agents with roles
researcher = Agent(
    role="Senior Research Analyst",
    goal="Find comprehensive information about the topic",
    backstory="Expert at finding and synthesizing information",
    tools=[search_tool, scrape_tool],
    llm=llm
)

writer = Agent(
    role="Technical Writer",
    goal="Write clear, accurate reports from research",
    backstory="Experienced at distilling complex topics",
    llm=llm
)

reviewer = Agent(
    role="Quality Reviewer",
    goal="Ensure accuracy and completeness",
    backstory="Detail-oriented fact checker",
    llm=llm
)

# Define tasks
research_task = Task(
    description="Research {topic} thoroughly",
    agent=researcher,
    expected_output="Detailed research findings"
)

write_task = Task(
    description="Write a report based on the research",
    agent=writer,
    expected_output="Well-structured report",
    context=[research_task]  # depends on research
)

review_task = Task(
    description="Review the report for accuracy",
    agent=reviewer,
    expected_output="Reviewed and approved report",
    context=[write_task]
)

# Run crew
crew = Crew(
    agents=[researcher, writer, reviewer],
    tasks=[research_task, write_task, review_task],
    process="sequential"  # or "hierarchical"
)

result = crew.kickoff(inputs={"topic": "RAG systems"})
```

### 3.3 AutoGen (Microsoft)

```python
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager

# Define agents
planner = AssistantAgent(
    name="Planner",
    system_message="You break complex tasks into steps.",
    llm_config=llm_config
)

coder = AssistantAgent(
    name="Coder",
    system_message="You write Python code to solve tasks.",
    llm_config=llm_config
)

critic = AssistantAgent(
    name="Critic",
    system_message="You review code and suggest improvements.",
    llm_config=llm_config
)

executor = UserProxyAgent(
    name="Executor",
    human_input_mode="NEVER",
    code_execution_config={"work_dir": "workspace"}
)

# Group chat — agents collaborate
group_chat = GroupChat(
    agents=[planner, coder, critic, executor],
    messages=[],
    max_round=10
)

manager = GroupChatManager(groupchat=group_chat, llm_config=llm_config)
executor.initiate_chat(manager, message="Build a data pipeline for...")
```

### 3.4 OpenAI Swarm

```python
from swarm import Swarm, Agent

client = Swarm()

# Agents hand off to each other
def transfer_to_analyst():
    return analyst_agent

def transfer_to_writer():
    return writer_agent

researcher = Agent(
    name="Researcher",
    instructions="You research topics. When done, hand off to analyst.",
    functions=[search_tool, transfer_to_analyst]
)

analyst_agent = Agent(
    name="Analyst",
    instructions="You analyze research findings. When done, hand off to writer.",
    functions=[transfer_to_writer]
)

writer_agent = Agent(
    name="Writer",
    instructions="You write the final report based on analysis.",
    functions=[]
)

# Run — agents hand off control automatically
response = client.run(agent=researcher, messages=[{"role": "user", "content": "..."}])
```

### 3.5 Claude Agent SDK (Anthropic)

```python
from claude_agent_sdk import Agent, tool

@tool
def search_documents(query: str) -> str:
    """Search the knowledge base for relevant documents."""
    return vector_store.search(query)

@tool
def run_sql(query: str) -> str:
    """Execute SQL query against the database."""
    return db.execute(query)

agent = Agent(
    model="claude-sonnet-4-6",
    tools=[search_documents, run_sql],
    system_prompt="You are a data analyst assistant..."
)

# Agent autonomously decides which tools to use and when
result = agent.run("What were our top customers last quarter?")
```

### Framework Comparison

| Framework | Pattern | Strengths | Best For |
|-----------|---------|-----------|----------|
| **LangGraph** | Graph-based, any topology | Most flexible, production-ready, checkpointing | Complex workflows, stateful agents |
| **CrewAI** | Role-based teams | Easy to define, role/backstory metaphor | Team simulations, content pipelines |
| **AutoGen** | Conversation-based | Code execution, group chat | Coding tasks, collaborative problem-solving |
| **Swarm** | Handoff-based | Lightweight, simple | Conversational routing, customer support |
| **Claude Agent SDK** | Tool-using single agent | Native Claude integration | Single-agent with tools |

---

## 4. Multi-Agent RAG Patterns

### 4.1 Specialized Retrieval Agents

```
User Query → Router Agent
               ├── Vector Search Agent (semantic search over docs)
               ├── SQL Agent (structured data queries)
               ├── API Agent (real-time data from external APIs)
               └── Web Search Agent (internet search for fresh info)
             → Synthesis Agent → Response
```

Each agent is an expert in one data source.

### 4.2 Multi-Agent CRAG

```
Query → Retrieval Agent → Grading Agent
                            ├── RELEVANT → Synthesis Agent → Response
                            ├── AMBIGUOUS → Query Rewrite Agent → Retrieval Agent (loop)
                            └── IRRELEVANT → Web Search Agent → Synthesis Agent → Response
```

### 4.3 Plan-and-Execute RAG

```
Query → Planner Agent
          │
          ├── Step 1: "Search for company revenue" → Search Agent → result
          ├── Step 2: "Search for competitor revenue" → Search Agent → result
          ├── Step 3: "Calculate growth rates" → Math Agent → result
          └── Step 4: "Write comparison report" → Writer Agent → result
          │
        Replanner Agent (adjusts plan if steps fail)
          │
        Final Response
```

### 4.4 Conversational RAG with Memory Agent

```
User message → Memory Agent (fetch conversation history + user context)
             → Intent Agent (classify: question, follow-up, clarification, chitchat)
             → RAG Agent (retrieve + generate)
             → Memory Agent (store new context for future turns)
             → Response
```

---

## 5. State Management

### 5.1 Shared State (Most Common)

```python
# All agents read/write to a shared state dictionary
class SharedState(TypedDict):
    query: str
    sub_queries: list[str]
    retrieved_docs: list[Document]
    draft_answer: str
    critique: str
    final_answer: str
    iteration: int
    metadata: dict
```

- Simple, easy to debug
- Risk: agents may overwrite each other's state
- LangGraph uses this pattern

### 5.2 Message Passing

```
Agent A sends message → Message Queue → Agent B receives

Formats:
- Direct messages between agents
- Shared conversation history (AutoGen style)
- Event-driven (publish/subscribe)
```

- Looser coupling between agents
- Better for async/distributed systems
- Harder to debug

### 5.3 Blackboard Pattern

```
┌─────────────────────────────────────┐
│          Blackboard (shared)         │
│                                     │
│  query: "..."                       │
│  research_findings: [...]           │
│  analysis: "..."                    │
│  draft: "..."                       │
│  status: "review_needed"            │
└──────────┬──────────────────────────┘
           │
    Agents read/write to blackboard
    Controller decides which agent runs next based on blackboard state
```

---

## 6. Communication Patterns

### 6.1 Tool Calling (Agent → Tool → Agent)

```
Agent thinks: "I need to search for documents"
  → Calls search_tool(query="...")
  → Gets results
  → Continues reasoning
```

- Most common for single agents with tools
- Agent maintains control flow

### 6.2 Handoff (Agent → Agent)

```
Agent A: "I've done my part. Transferring to Agent B."
  → Context passed to Agent B
  → Agent B takes over completely
  → Agent A is no longer active
```

- Clean separation of responsibility
- Swarm pattern uses this

### 6.3 Delegation (Manager → Worker → Manager)

```
Manager: "Agent B, please analyze this data: {data}"
  → Agent B processes
  → Returns result to Manager
  → Manager continues orchestrating
```

- Manager retains control
- Can delegate to multiple workers

### 6.4 Broadcast (One → Many)

```
Orchestrator sends same query to all agents
  → Agent A responds
  → Agent B responds
  → Agent C responds
  → Orchestrator merges/selects best
```

- Good for ensemble approaches
- Redundancy improves reliability

---

## 7. Error Handling & Reliability

### 7.1 Retry with Fallback

```python
async def reliable_agent_call(agent, input, max_retries=3):
    for attempt in range(max_retries):
        try:
            result = await agent.run(input)
            if quality_check(result):
                return result
            # Quality too low — retry with feedback
            input = add_feedback(input, "Previous attempt was insufficient. Be more thorough.")
        except Exception as e:
            if attempt == max_retries - 1:
                return fallback_agent.run(input)  # simpler fallback
    return "Unable to process request"
```

### 7.2 Timeout & Circuit Breaker

```python
import asyncio

async def agent_with_timeout(agent, input, timeout_seconds=30):
    try:
        return await asyncio.wait_for(agent.run(input), timeout=timeout_seconds)
    except asyncio.TimeoutError:
        return fallback_response()

# Circuit breaker: if agent fails N times, stop calling it
class CircuitBreaker:
    def __init__(self, failure_threshold=5, reset_timeout=60):
        self.failures = 0
        self.threshold = failure_threshold
        self.state = "CLOSED"  # CLOSED=normal, OPEN=blocking, HALF_OPEN=testing

    def call(self, agent, input):
        if self.state == "OPEN":
            raise Exception("Circuit breaker open — agent unavailable")
        try:
            result = agent.run(input)
            self.failures = 0
            self.state = "CLOSED"
            return result
        except:
            self.failures += 1
            if self.failures >= self.threshold:
                self.state = "OPEN"
            raise
```

### 7.3 Human-in-the-Loop

```python
# LangGraph interrupt pattern
from langgraph.graph import StateGraph

def sensitive_action(state):
    # Pause and wait for human approval
    return {"pending_action": "delete_record_123", "needs_approval": True}

graph.add_node("sensitive_action", sensitive_action)

# At runtime
config = {"configurable": {"thread_id": "user-123"}}
result = app.invoke(state, config)

if result["needs_approval"]:
    # Show to human, wait for approval
    human_decision = get_human_input()
    # Resume graph with decision
    app.invoke({"approved": human_decision}, config)
```

---

## 8. Multi-Agent Evaluation

| What to Evaluate | Metrics |
|-----------------|---------|
| **Individual agent quality** | Task success rate, accuracy, latency per agent |
| **Orchestration quality** | Correct routing %, unnecessary agent calls, loop detection |
| **End-to-end quality** | Final answer correctness, faithfulness, user satisfaction |
| **Efficiency** | Total tokens used, number of LLM calls, wall clock time |
| **Robustness** | Error recovery rate, graceful degradation |

### Cost Tracking

```python
# Track cost per agent per query
class CostTracker:
    def __init__(self):
        self.costs = {}

    def log(self, agent_name, input_tokens, output_tokens, model):
        cost = calculate_cost(input_tokens, output_tokens, model)
        self.costs.setdefault(agent_name, []).append(cost)

    def report(self):
        for agent, costs in self.costs.items():
            print(f"{agent}: avg ${sum(costs)/len(costs):.4f}, total ${sum(costs):.2f}")

# Common issue: agent loops burn tokens
# Always set max_iterations and token budgets
```

---

## 9. Production Considerations

### 9.1 When NOT to Use Multi-Agent

- Simple Q&A → single agent + tools is enough
- Low latency requirement → multi-agent adds overhead
- Limited budget → more agents = more LLM calls = more cost
- Simple pipeline → sequential chain is simpler than agents

**Rule of thumb:** Start with single agent + tools. Add agents only when single agent struggles with the complexity.

### 9.2 Observability

```
Essential logging for multi-agent systems:

1. Trace ID — links all agent calls for a single user request
2. Agent ID — which agent ran
3. Input/Output — what went in, what came out
4. Decision log — WHY the orchestrator chose this agent
5. Token usage — per agent, per call
6. Latency — per agent, total
7. Errors — failures, retries, fallbacks

Tools: LangSmith, Langfuse, Phoenix (Arize), OpenTelemetry
```

### 9.3 Deployment

```
Option A: Monolith (all agents in one service)
  ✓ Simple deployment, shared memory
  ✗ Can't scale agents independently

Option B: Microservices (each agent is a service)
  ✓ Independent scaling, language-agnostic
  ✗ Network latency, complex deployment

Option C: Hybrid (orchestrator + worker pools)
  ✓ Balanced — orchestrator is monolith, workers scale
  ✗ Medium complexity

For most teams: start monolith, split when you need to scale specific agents
```

---

## 10. Common Interview Questions

### Conceptual

1. **When would you use multi-agent over single agent?**
   → When the task requires: (a) different expertise (search vs analysis vs writing), (b) parallel execution for speed, (c) quality through adversarial checking, (d) complex multi-step workflows with branching logic. Single agent + tools is sufficient for most straightforward tasks.

2. **How do you prevent infinite loops in multi-agent systems?**
   → Max iteration limits, token budget caps, cycle detection in the graph, timeout per agent call, monotonically increasing progress checks (if no progress after N steps → terminate).

3. **How do agents share context without losing information?**
   → Shared state object (LangGraph), message history (AutoGen), explicit handoff with context summary, blackboard pattern. Key: decide what each agent NEEDS vs what's noise — don't pass everything.

4. **What's the difference between an agent and a chain?**
   → Chain: fixed sequence of steps, deterministic. Agent: LLM decides what to do next, dynamic, can loop/branch. Agent = chain + decision-making + tool use. Use chains when the workflow is predictable, agents when it's not.

### Architecture

5. **Design a multi-agent system for customer support.**
   ```
   User → Intent Classifier Agent
            ├── FAQ Agent (simple questions → knowledge base)
            ├── Troubleshooting Agent (diagnose issues step by step)
            ├── Billing Agent (account/payment queries → SQL + policies)
            └── Escalation Agent (complex → create ticket, notify human)
          → Response with handoff if needed
   ```

6. **Design a multi-agent system for code generation.**
   ```
   User → Planner Agent (break task into steps)
        → Coder Agent (write code)
        → Reviewer Agent (review for bugs, style, security)
        → Test Agent (write + run tests)
        → Iterate until tests pass or max retries
   ```

7. **How would you add a new agent to an existing system?**
   → Define the agent's role + system prompt, register it with the orchestrator/supervisor, update routing logic to include new agent, add evaluation for the new agent, deploy behind a feature flag, A/B test against existing system.

### Debugging

8. **Your multi-agent system is producing wrong answers. How do you debug?**
   → Trace the full execution: (1) Was the right agent selected? Check router/supervisor decision. (2) Did the agent receive the right input? Check state passing. (3) Did the agent produce good output? Evaluate individually. (4) Was the synthesis correct? Check final aggregation. Isolate the failing component.

9. **Your multi-agent system is too slow. How do you optimize?**
   → (1) Parallelize independent agents (fan-out). (2) Use faster/smaller models for simple agents (router, classifier). (3) Cache agent outputs. (4) Reduce number of agent hops. (5) Use async execution. (6) Eliminate unnecessary agents — maybe one agent can handle two roles.

10. **Your multi-agent system costs too much. How do you reduce cost?**
    → (1) Use cheaper models for simple tasks (haiku for routing, opus for synthesis). (2) Reduce max iterations. (3) Cache common queries. (4) Minimize context passed between agents (summarize, don't forward everything). (5) Add early termination — stop when answer is "good enough". (6) Monitor per-agent token usage and optimize the most expensive one.

### Comparison

11. **LangGraph vs CrewAI vs AutoGen — when to pick which?**
    → **LangGraph**: production systems, complex state machines, need checkpointing/human-in-loop, most flexible. **CrewAI**: rapid prototyping, role-based workflows, content generation pipelines. **AutoGen**: code generation tasks, collaborative problem-solving, research. **Swarm**: simple conversational routing, customer support bots.

12. **Supervisor vs Swarm pattern — trade-offs?**
    → **Supervisor**: centralized control, easier to debug, single point of failure, can become bottleneck. **Swarm**: decentralized, more resilient, harder to debug (no single place to inspect), agents must be trusted to route correctly. Supervisor for critical workflows, Swarm for flexible conversational agents.

---

## 11. End-to-End Example: Multi-Agent RAG System

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal

class RAGState(TypedDict):
    query: str
    query_type: str
    sub_queries: list[str]
    retrieved_docs: list[str]
    draft_answer: str
    critique: str
    final_answer: str
    iteration: int

# --- Agent Nodes ---

def classifier(state: RAGState) -> RAGState:
    """Classify query complexity"""
    prompt = f"Classify: SIMPLE, MULTI_HOP, or ANALYTICAL\nQuery: {state['query']}"
    query_type = llm.invoke(prompt).strip()
    return {"query_type": query_type}

def query_decomposer(state: RAGState) -> RAGState:
    """Break complex queries into sub-queries"""
    prompt = f"Break into sub-queries:\n{state['query']}"
    subs = llm.invoke(prompt)
    return {"sub_queries": parse_list(subs)}

def retriever(state: RAGState) -> RAGState:
    """Retrieve docs for all queries"""
    queries = state.get("sub_queries", [state["query"]])
    all_docs = []
    for q in queries:
        docs = vector_store.search(q, k=5)
        all_docs.extend(docs)
    return {"retrieved_docs": deduplicate(all_docs)}

def generator(state: RAGState) -> RAGState:
    """Generate answer from retrieved docs"""
    prompt = f"Context: {state['retrieved_docs']}\nQuestion: {state['query']}\nAnswer:"
    answer = llm.invoke(prompt)
    return {"draft_answer": answer, "iteration": state.get("iteration", 0) + 1}

def critic(state: RAGState) -> RAGState:
    """Evaluate answer quality"""
    prompt = f"""Evaluate this answer:
    Query: {state['query']}
    Context: {state['retrieved_docs']}
    Answer: {state['draft_answer']}

    Is it faithful, complete, and relevant? Reply PASS or FAIL with reason."""
    critique = llm.invoke(prompt)
    return {"critique": critique}

def finalizer(state: RAGState) -> RAGState:
    return {"final_answer": state["draft_answer"]}

# --- Routing ---

def route_by_type(state: RAGState) -> str:
    if state["query_type"] == "SIMPLE":
        return "retriever"
    return "decomposer"

def route_after_critic(state: RAGState) -> str:
    if "PASS" in state["critique"] or state["iteration"] >= 3:
        return "finalizer"
    return "retriever"  # retry with refined retrieval

# --- Build Graph ---

graph = StateGraph(RAGState)
graph.add_node("classifier", classifier)
graph.add_node("decomposer", query_decomposer)
graph.add_node("retriever", retriever)
graph.add_node("generator", generator)
graph.add_node("critic", critic)
graph.add_node("finalizer", finalizer)

graph.set_entry_point("classifier")
graph.add_conditional_edges("classifier", route_by_type)
graph.add_edge("decomposer", "retriever")
graph.add_edge("retriever", "generator")
graph.add_edge("generator", "critic")
graph.add_conditional_edges("critic", route_after_critic)
graph.add_edge("finalizer", END)

app = graph.compile()

# Run
result = app.invoke({"query": "Compare AWS and GCP pricing for compute services"})
print(result["final_answer"])
```

```
Execution trace:
  classifier → "MULTI_HOP"
  decomposer → ["AWS compute pricing", "GCP compute pricing"]
  retriever → [doc1, doc2, doc3, doc4, doc5, doc6]
  generator → draft comparison answer
  critic → "FAIL: missing GCP spot instance pricing"
  retriever → [doc4, doc5, doc7, doc8]  (refined)
  generator → improved answer
  critic → "PASS"
  finalizer → return answer
```
