# MCP (Model Context Protocol) — Interview Guide

---

## 1. What is MCP?

```
Without MCP:
  LLM App ──custom code──▶ Tool A
  LLM App ──custom code──▶ Tool B    N apps × M tools = N×M integrations
  LLM App ──custom code──▶ Tool C

With MCP:
  LLM App ──MCP──▶ MCP Server A
  LLM App ──MCP──▶ MCP Server B      N apps × 1 protocol = N+M integrations
  LLM App ──MCP──▶ MCP Server C
```

**MCP = USB-C for AI applications**

- Open protocol by Anthropic (Nov 2024)
- Standardized way for LLMs to connect to external tools, data, and services
- Client-server architecture over JSON-RPC 2.0
- Language agnostic — Python, TypeScript, Java, Go SDKs available

---

## 2. Why MCP? (Problems It Solves)

| Problem | Without MCP | With MCP |
|---------|------------|----------|
| **Integration sprawl** | Custom code per tool per app | One protocol, plug any server into any client |
| **Context fragmentation** | Data scattered across systems | Unified access through MCP servers |
| **Tool standardization** | Every framework has its own tool format | Universal tool/resource/prompt format |
| **Reusability** | Build Slack integration for each app | Build one MCP server, use everywhere |
| **Discovery** | Hard-coded tool lists | Dynamic tool discovery at runtime |
| **Security** | Ad-hoc auth per integration | Standardized capability negotiation |

---

## 3. MCP Architecture

```
┌─────────────┐         ┌─────────────────┐         ┌──────────────┐
│  MCP Host   │         │   MCP Client    │         │  MCP Server  │
│             │ contains│                 │ connects │              │
│ (Claude     │────────▶│ (Protocol       │────────▶│ (Exposes     │
│  Desktop,   │         │  handler inside │  JSON   │  tools,      │
│  IDE,       │         │  the host app)  │  RPC    │  resources,  │
│  Your App)  │         │                 │         │  prompts)    │
└─────────────┘         └─────────────────┘         └──────┬───────┘
                                                           │
                                                    ┌──────▼───────┐
                                                    │  External    │
                                                    │  Systems     │
                                                    │  (DB, API,   │
                                                    │   Files...)  │
                                                    └──────────────┘
```

**Three roles:**
- **Host** — the application the user interacts with (Claude Desktop, VS Code, your app)
- **Client** — lives inside the host, manages connection to servers (1 client per server)
- **Server** — exposes capabilities (tools, resources, prompts) to the client

---

## 4. Three Primitives (Core Concepts)

### 4.1 Tools (Model-Controlled)

```
LLM decides WHEN to call a tool based on user's query.

Example tools:
  - search_documents(query: str) → list[Document]
  - run_sql(query: str) → QueryResult
  - send_email(to: str, subject: str, body: str) → bool
  - create_jira_ticket(title: str, description: str) → TicketID
```

- Functions the LLM can invoke
- LLM sees tool name + description + input schema
- LLM autonomously decides which tools to call
- Most commonly used primitive

### 4.2 Resources (Application-Controlled)

```
Application decides WHEN to expose data to the LLM.

Example resources:
  - file://project/README.md → file contents
  - db://users/schema → database schema
  - api://orders/recent → recent orders data
  - config://app/settings → application config
```

- Data/content exposed to the LLM as context
- Identified by URI (like REST resources)
- Application or user selects which resources to attach
- Can be static or dynamic (subscriptions for live updates)
- Think: "read-only data the model can see"

### 4.3 Prompts (User-Controlled)

```
User selects a prompt template to structure interaction.

Example prompts:
  - "code-review" → structured code review template
  - "explain-error" → error explanation with context template
  - "summarize-meeting" → meeting notes summarization template
```

- Pre-built prompt templates with arguments
- User explicitly selects them (like slash commands)
- Ensure consistent, high-quality interactions
- Can include embedded resources and tool calls

### Comparison

| Primitive | Controlled By | Direction | Analogy |
|-----------|--------------|-----------|---------|
| **Tools** | LLM (model) | LLM → Server → External system | Functions the AI can call |
| **Resources** | Application | Server → LLM (as context) | Files/data the AI can read |
| **Prompts** | User | User → LLM (as instruction) | Templates the user picks |

---

## 5. Transport Mechanisms

### 5.1 stdio (Standard I/O)

```
Host process ──stdin/stdout──▶ Server process (child)

- Server runs as a subprocess of the host
- Communication over stdin/stdout pipes
- Best for local tools (file system, local DB)
- Simple, low latency, no network setup
```

### 5.2 Streamable HTTP (SSE)

```
Client ──HTTP POST──▶ Server endpoint (/mcp)
Client ◀──SSE stream── Server (server-initiated messages)

- Server runs as a standalone HTTP service
- Can be deployed remotely (cloud, container)
- Supports authentication (OAuth 2.0, API keys)
- Best for shared/remote servers
```

### 5.3 When to Use Which

| Transport | Use Case |
|-----------|----------|
| **stdio** | Local development, file system access, CLI tools, IDE integrations |
| **Streamable HTTP** | Remote servers, multi-user, cloud deployment, production |

---

## 6. Building MCP Servers

### 6.1 Python Server (FastMCP)

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("rag-server")

# --- Tools ---
@mcp.tool()
def search_knowledge_base(query: str, top_k: int = 5) -> str:
    """Search the RAG knowledge base for relevant documents."""
    results = vector_store.similarity_search(query, k=top_k)
    return "\n\n".join([
        f"[Source: {r.metadata['source']}]\n{r.page_content}"
        for r in results
    ])

@mcp.tool()
def ingest_document(file_path: str) -> str:
    """Add a new document to the knowledge base."""
    chunks = text_splitter.split(load_document(file_path))
    vector_store.add_documents(chunks)
    return f"Ingested {len(chunks)} chunks from {file_path}"

# --- Resources ---
@mcp.resource("kb://stats")
def knowledge_base_stats() -> str:
    """Current knowledge base statistics."""
    return f"Documents: {vector_store.count()}, Last updated: {last_update}"

@mcp.resource("kb://collections/{name}")
def get_collection(name: str) -> str:
    """Get details about a specific collection."""
    return json.dumps(vector_store.get_collection_info(name))

# --- Prompts ---
@mcp.prompt()
def rag_query(question: str) -> str:
    """Standard RAG query with instructions."""
    return f"""Answer the following question using ONLY the provided context.
If the context doesn't contain the answer, say "I don't have enough information."
Cite sources using [Source: filename] format.

Question: {question}"""

# Run server
if __name__ == "__main__":
    mcp.run(transport="stdio")  # or transport="sse" for HTTP
```

### 6.2 TypeScript Server

```typescript
import { McpServer, ResourceTemplate } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";

const server = new McpServer({ name: "rag-server", version: "1.0.0" });

// Tool
server.tool(
  "search_knowledge_base",
  { query: z.string(), top_k: z.number().default(5) },
  async ({ query, top_k }) => {
    const results = await vectorStore.search(query, top_k);
    return { content: [{ type: "text", text: JSON.stringify(results) }] };
  }
);

// Resource
server.resource(
  "kb-stats",
  "kb://stats",
  async (uri) => ({
    contents: [{ uri: uri.href, text: await getStats(), mimeType: "application/json" }]
  })
);

// Run
const transport = new StdioServerTransport();
await server.connect(transport);
```

---

## 7. MCP Server Types & Use Cases

### 7.1 Data Source Servers

| Server | What it does |
|--------|-------------|
| **Filesystem** | Read/write/search local files |
| **PostgreSQL / MySQL** | Query databases, inspect schemas |
| **S3 / GCS** | Access cloud storage buckets |
| **Google Drive** | Read/search Google Docs, Sheets |
| **Notion** | Access Notion pages and databases |
| **MongoDB** | Query document databases |

### 7.2 Developer Tool Servers

| Server | What it does |
|--------|-------------|
| **GitHub** | PRs, issues, repos, code search |
| **GitLab** | Same for GitLab |
| **Jira** | Read/create/update tickets |
| **Linear** | Issue tracking |
| **Sentry** | Error monitoring, stack traces |
| **Docker** | Manage containers |

### 7.3 Communication Servers

| Server | What it does |
|--------|-------------|
| **Slack** | Read/send messages, search channels |
| **Email (IMAP/SMTP)** | Read/send emails |
| **Discord** | Bot interactions |
| **Teams** | Microsoft Teams integration |

### 7.4 Search & Knowledge Servers

| Server | What it does |
|--------|-------------|
| **Brave Search** | Web search |
| **Google Search** | Web search |
| **Wikipedia** | Knowledge lookup |
| **Arxiv** | Research paper search |
| **Vector DB (Pinecone/Qdrant/Weaviate)** | Semantic search |

### 7.5 Compute & Action Servers

| Server | What it does |
|--------|-------------|
| **Code Interpreter** | Execute Python/JS code safely |
| **Browser (Puppeteer/Playwright)** | Web scraping, automation |
| **Kubernetes** | Cluster management |
| **AWS** | Cloud resource management |
| **Stripe** | Payment operations |

---

## 8. MCP in RAG Systems

### 8.1 Basic RAG with MCP

```
User query → LLM Client (MCP Host)
               │
               ├── MCP Server: Vector DB
               │     tool: search_documents(query) → relevant chunks
               │
               ├── MCP Server: Document Store
               │     resource: doc://recent → latest documents
               │
               └── LLM generates answer using retrieved context
```

### 8.2 Multi-Source RAG with MCP

```
User: "What's our API uptime and any related customer complaints?"

LLM (MCP Host) connects to:
  ├── MCP Server: Grafana      → tool: query_metrics("api uptime")
  ├── MCP Server: PostgreSQL   → tool: run_sql("SELECT * FROM incidents...")
  ├── MCP Server: Zendesk      → tool: search_tickets("api downtime complaints")
  ├── MCP Server: Slack        → tool: search_messages("#incidents", "api")
  └── MCP Server: Confluence   → tool: search_docs("API SLA")

LLM synthesizes all sources into unified answer
```

**This is Agentic RAG powered by MCP** — the LLM dynamically decides which servers (data sources) to query.

### 8.3 RAG Pipeline as MCP Servers

```
Break your RAG pipeline into MCP servers:

┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│ Ingestion   │     │ Retrieval   │     │ Generation  │
│ MCP Server  │     │ MCP Server  │     │ MCP Server  │
│             │     │             │     │             │
│ • ingest()  │     │ • search()  │     │ • generate()│
│ • chunk()   │     │ • rerank()  │     │ • cite()    │
│ • embed()   │     │ • filter()  │     │ • validate()│
└─────────────┘     └─────────────┘     └─────────────┘

Benefits:
- Each component is independently deployable
- Swap vector DB without changing anything else
- Different teams own different servers
- Test each component in isolation
```

### 8.4 MCP + Multi-Agent RAG

```
Orchestrator Agent (MCP Host)
  │
  ├── Research Agent ──── MCP Server: Vector DB + Web Search
  │
  ├── SQL Agent ───────── MCP Server: PostgreSQL
  │
  ├── Analysis Agent ──── MCP Server: Python Interpreter
  │
  └── Report Agent ────── MCP Server: Google Docs (write output)

Each agent connects to specialized MCP servers for its domain.
Orchestrator routes queries to the right agent.
```

---

## 9. Advanced MCP Patterns

### 9.1 Dynamic Tool Discovery

```python
# Server registers tools at startup
# Client discovers available tools dynamically

# Client side
tools = await client.list_tools()
# Returns: [{"name": "search", "description": "...", "inputSchema": {...}}, ...]

# LLM sees available tools and decides which to use
# No hard-coding tool lists — servers can add/remove tools dynamically
```

**Why it matters:**
- Deploy new MCP server → LLM can immediately use its tools
- Feature flags on tools (enable/disable without code changes)
- Different tools for different users/roles

### 9.2 Resource Subscriptions (Live Data)

```python
# Client subscribes to a resource
await client.subscribe("metrics://api/latency")

# Server pushes updates when data changes
@mcp.resource("metrics://api/latency")
async def api_latency():
    return get_current_latency()

# Notification sent to client when resource changes
# Client can refresh LLM context with latest data
```

- Real-time data feeds into LLM context
- No polling — server pushes changes
- Great for monitoring dashboards, live metrics

### 9.3 Composable MCP Servers (Server Chains)

```
MCP Server A (data enrichment)
  │
  └── connects to MCP Server B (raw data source)

Example:
  "Smart Search" MCP Server
    ├── Receives search query
    ├── Calls "Vector DB" MCP Server for semantic results
    ├── Calls "BM25" MCP Server for keyword results
    ├── Merges with RRF
    └── Returns fused results

One MCP server acting as a client to other MCP servers
```

### 9.4 Authentication & Authorization

```
MCP supports OAuth 2.0 for remote servers:

Client → Server: "I want to connect"
Server → Client: "Authenticate via OAuth"
Client → Auth Provider: OAuth flow
Auth Provider → Client: Access token
Client → Server: "Here's my token" + tool calls

Per-tool authorization:
  - Admin user  → sees: [search, ingest, delete, configure]
  - Regular user → sees: [search] only
  - Tools filtered based on user's permissions
```

### 9.5 Sampling (Server-Initiated LLM Calls)

```
Normally:  LLM → calls tools on → MCP Server
Sampling:  MCP Server → requests LLM completion from → Host

Example: Ingestion server needs to summarize a document
  1. Server receives document to ingest
  2. Server asks Host's LLM: "Summarize this document"
  3. LLM returns summary
  4. Server stores summary as metadata alongside chunks

Server gets LLM capabilities WITHOUT bundling its own LLM
```

- Server can request the host to do LLM inference
- Human-in-the-loop: host can approve/reject sampling requests
- Keeps LLM control with the host (security)

### 9.6 Multi-Tenant MCP

```
MCP Server handles multiple users:

User A → Client A → MCP Server → data scoped to User A
User B → Client B → MCP Server → data scoped to User B

Implementation:
  - Auth token identifies the user
  - Server filters data/tools based on user context
  - Tenant isolation at the server level
```

---

## 10. MCP vs Alternatives

| Approach | What it is | vs MCP |
|----------|-----------|--------|
| **Function calling** | LLM vendor's native tool format | MCP wraps this — adds discovery, transport, resources |
| **LangChain tools** | Framework-specific tool abstraction | MCP is framework-agnostic, works with any client |
| **OpenAPI/Swagger** | REST API specification | MCP is purpose-built for LLM interaction, not just API docs |
| **Plugins (ChatGPT)** | OpenAI's plugin system | MCP is open protocol, not vendor-locked |
| **Custom API wrappers** | Bespoke integrations | MCP standardizes the interface, reusable across apps |

**MCP's unique advantages:**
- Protocol-level standard (not framework-specific)
- Three primitives (tools + resources + prompts) vs just tools
- Bidirectional (sampling — server can request LLM calls)
- Transport-agnostic (stdio, HTTP, WebSocket)
- Open source, growing ecosystem

---

## 11. Building a Production MCP Server

### Best Practices

```python
from mcp.server.fastmcp import FastMCP, Context

mcp = FastMCP("production-rag-server")

# 1. Descriptive tool names and docstrings (LLM reads these!)
@mcp.tool()
async def search_knowledge_base(
    query: str,
    collection: str = "default",
    top_k: int = 5,
    filters: dict = None,
    ctx: Context = None
) -> str:
    """Search the knowledge base for documents relevant to the query.

    Use this when the user asks questions about company policies, product docs,
    or internal knowledge. Returns ranked passages with source citations.

    Args:
        query: Natural language search query
        collection: Which collection to search (default, engineering, legal, hr)
        top_k: Number of results to return (1-20)
        filters: Optional metadata filters {"department": "engineering", "year": 2024}
    """
    # 2. Input validation
    if top_k > 20:
        top_k = 20
    if collection not in VALID_COLLECTIONS:
        return f"Invalid collection. Choose from: {VALID_COLLECTIONS}"

    # 3. Progress reporting for long operations
    await ctx.report_progress(0, 100, "Searching...")

    results = await vector_store.search(query, collection, top_k, filters)

    await ctx.report_progress(100, 100, "Done")

    # 4. Structured, LLM-friendly output
    if not results:
        return "No relevant documents found for this query."

    formatted = []
    for i, r in enumerate(results, 1):
        formatted.append(
            f"[{i}] (Score: {r.score:.2f}) Source: {r.metadata['source']}\n{r.content}"
        )
    return "\n\n---\n\n".join(formatted)

# 5. Error handling
@mcp.tool()
async def ingest_document(file_path: str, collection: str = "default") -> str:
    """Add a document to the knowledge base for future retrieval."""
    try:
        if not os.path.exists(file_path):
            return f"Error: File not found at {file_path}"
        chunks = await process_document(file_path)
        await vector_store.add(chunks, collection)
        return f"Successfully ingested {len(chunks)} chunks into '{collection}'"
    except UnsupportedFormatError:
        return f"Error: Unsupported file format. Supported: PDF, DOCX, TXT, MD"
    except Exception as e:
        logging.error(f"Ingestion failed: {e}")
        return f"Error: Ingestion failed. Please try again."

# 6. Logging
import logging
logging.basicConfig(level=logging.INFO)
```

### Key Principles

1. **Tool descriptions are prompts** — the LLM uses them to decide WHEN to call. Be specific, include examples of when to use/not use.
2. **Return LLM-friendly text** — not raw JSON dumps. Format for readability.
3. **Validate inputs** — don't trust LLM-generated parameters blindly.
4. **Handle errors gracefully** — return error messages, don't crash.
5. **Keep tools focused** — one tool = one capability. Don't make a "do everything" tool.
6. **Limit output size** — truncate large results, paginate if needed.

---

## 12. Interview Questions

### Conceptual

1. **What is MCP and why does it matter?**
   → Open protocol by Anthropic that standardizes how LLMs connect to external tools and data. Like USB-C for AI — build one integration, use it across any MCP-compatible host. Solves the N×M integration problem (N apps × M tools) by making it N+M.

2. **Explain the three MCP primitives.**
   → **Tools**: functions the LLM can call (model-controlled). **Resources**: data exposed to the LLM as context (app-controlled). **Prompts**: templates the user selects (user-controlled). Each serves a different control plane — who decides when to use it.

3. **How is MCP different from regular function calling?**
   → Function calling is a model capability (LLM decides to call a function). MCP is a protocol that WRAPS function calling with: standardized transport, dynamic tool discovery, resources (read-only data), prompts (templates), authentication, bidirectional communication (sampling). Function calling is one feature; MCP is the full integration layer.

4. **When would you NOT use MCP?**
   → (a) Simple single-tool integration — overkill, just use function calling. (b) Latency-critical path — protocol overhead. (c) No LLM involved — MCP is for LLM ↔ tool communication. (d) Internal function calls within your app — MCP is for crossing system boundaries.

### Architecture

5. **How would you use MCP in a RAG system?**
   → Expose vector DB as an MCP server with `search` tool, expose document store as resources, expose ingestion as a tool. LLM host connects to the RAG MCP server and autonomously decides when to retrieve. Multiple data sources = multiple MCP servers. The LLM becomes the orchestrator choosing which sources to query.

6. **stdio vs HTTP transport — when to use which?**
   → **stdio**: local tools, development, single-user, low latency (file system, local DB). **HTTP**: remote/shared servers, production, multi-user, needs auth (SaaS APIs, shared databases, cloud services).

7. **How do you handle authentication in MCP?**
   → OAuth 2.0 for remote servers. Client authenticates via OAuth flow, gets access token, sends with requests. Server validates token and scopes. Per-tool authorization: filter available tools based on user's role/permissions. For stdio (local): host process permissions suffice.

8. **Design an MCP architecture for a company's internal AI assistant.**
   ```
   Employee → Claude Desktop (Host)
                ├── MCP: Confluence (search company docs)
                ├── MCP: Jira (read/create tickets)
                ├── MCP: Slack (search messages)
                ├── MCP: PostgreSQL (query internal data)
                ├── MCP: GitHub (code search, PRs)
                └── MCP: HR System (policy lookups)

   Auth: SSO → OAuth per server, role-based tool filtering
   ```

### Advanced

9. **What is MCP sampling and when would you use it?**
   → Sampling lets MCP servers REQUEST LLM completions from the host. Use case: ingestion server needs to summarize documents before storing, or a server needs to classify data. The server doesn't need its own LLM — it borrows the host's. Host maintains control (can approve/reject requests).

10. **How do you test MCP servers?**
    → (a) Unit test tool functions directly (they're just functions). (b) Use MCP Inspector (official debugging tool) to test interactively. (c) Integration test: connect a test client, call tools, verify responses. (d) LLM-in-the-loop test: give LLM access to server, run eval queries, check if it uses tools correctly.

11. **How do you version MCP servers without breaking clients?**
    → (a) Additive changes (new tools) are safe — clients discover dynamically. (b) Breaking changes to existing tools: version in tool name (`search_v2`), deprecate old gradually. (c) Use capability negotiation during initialization. (d) Semantic versioning on the server.

12. **Your MCP server is slow. How do you optimize?**
    → (a) Cache frequent tool results. (b) Async tool execution. (c) Reduce response payload size (paginate, summarize). (d) Connection pooling for DB servers. (e) Deploy closer to the host (reduce network latency). (f) Batch operations where possible.

13. **How does MCP relate to multi-agent systems?**
    → Each agent can be an MCP client connecting to specialized servers. Orchestrator agent routes to sub-agents, each with their own MCP server connections. MCP standardizes how agents access tools — swap agent frameworks without rebuilding integrations. MCP servers become the shared "tool layer" across all agents.

14. **What's the MCP ecosystem look like today?**
    → Hosts: Claude Desktop, VS Code (Copilot), Cursor, Windsurf, Claude Code. Pre-built servers: 50+ official/community (GitHub, Slack, Postgres, filesystem, Brave Search, etc.). SDKs: Python, TypeScript, Java, Kotlin, C#. Growing rapidly — becoming the de facto standard for LLM-tool integration.
