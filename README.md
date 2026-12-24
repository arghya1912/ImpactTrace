# ImpactTrace

A graph-enhanced RAG assistant for understanding microservice architectures and analyzing the potential impact of code and API changes. Built using the [OpenTelemetry Demo](https://github.com/open-telemetry/opentelemetry-demo) and its documentation.

**[Live demo](https://impacttrace.onrender.com/)** — password-protected portfolio deployment. An example LangSmith execution trace is available inside the app.

## Features

- Direct and indirect service dependency analysis with source-linked graph evidence.
- Document retrieval scoped to relevant services, with cited answers.
- Multi-tool queries for service impact, gRPC callers, Kafka producers and consumers, and documentation.
- LangGraph query routing, conversation memory, and role-based MCP tool authorization.
- Grounded answer generation with an evidence-only fallback when synthesis is unavailable.
- React interface with background job progress, dependency paths, and evidence inspection.

## Architecture

```mermaid
flowchart LR
    UI[Frontend] --> API[FastAPI]
    API --> LG[LangGraph]
    LG --> R[Graph-aware retrieval]
    LG --> MCP[Authorized MCP tools]
    MCP --> R
    R --> N[(Neo4j)]
    R --> Q[(Qdrant)]
    LG --> G[Gemini]
    LG --> P[(PostgreSQL)]
    LG -. Tracing .-> LS[LangSmith]
```

**Stack:** Python, FastAPI, LangGraph, MCP, Gemini, Neo4j, Qdrant, PostgreSQL (Neon), LangSmith, React, TypeScript, Docker, and Render.

## Example questions

- What could be affected if the payment API changes?
- Which services directly depend on it?
- Who calls `PaymentService.Charge`?
- How are orders published and consumed through Kafka?
- How can checkout create a custom tracing span?

## Run locally

The runtime requires a pre-indexed Neo4j graph and Qdrant collection matching the committed index metadata, plus Gemini and PostgreSQL configuration. Put connection strings, API keys, and demo credentials in an ignored local `.env.docker` file; never commit credentials. LangSmith tracing is optional.

```bash
docker build -t impacttrace:local .

# Initialize checkpoint tables in the configured database
docker run --rm --env-file .env.docker impacttrace:local \
  python -m memory.checkpoint_db

docker run --rm -p 127.0.0.1:8000:8000 \
  --env-file .env.docker \
  -e IMPACTTRACE_AUTH_REQUIRED=1 \
  -e IMPACTTRACE_MCP_ROLE=developer \
  impacttrace:local
```

Open `http://127.0.0.1:8000` and enter your configured demo credentials. Indexing and evaluation code are included in the repository.

## Limitations

ImpactTrace analyzes a pinned repository snapshot. Configured dependencies and candidate calls indicate potential impact, not proven runtime behavior. The free-tier deployment may have cold starts; conversation checkpoints persist, while local caches and in-memory jobs are ephemeral. The demo uses a shared login, not individual user accounts. Queries may be recorded in LangSmith; do not enter sensitive information.
