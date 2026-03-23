# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Activate environment
conda activate lotusenv

# Run a single Q&A test
python simple_qa_test.py

# Run batch Q&A evaluation
python test/batch_qa_test.py

# Start the FastAPI server
cd deploy && bash start.sh

# Run the table data pipeline
cd data_pipeline && bash run_process_table.sh
```

## Configuration

Copy `config/example.yaml` and fill in your values. Key fields:

- `persist_directory`: Path containing the vector store collections (`chroma`, `ts_chroma`, `bm25_index`, `table_chroma`)
- `embeddings_model_name`: Embedding model (default: `BAAI/bge-m3`)
- `llm_model_name` / `llm_base_url` / `llm_api_key`: OpenAI-compatible LLM endpoint
- `rerank_model` / `rerank_topk`: Reranker model and top-k results
- `bearer_token`: Auth token for the API

## Architecture

FinSagent is a financial-domain Agentic RAG system (Chinese language) built on **LangGraph** + **FastAPI**.

### Core Components (`src/core/`)

| File | Role |
|---|---|
| `ChatService.py` | Top-level entry point; manages multiple sessions |
| `SessionManager.py` | Single session; holds conversation history and LLM client |
| `AgenticRAG.py` | LangGraph workflow (state machine) definition |
| `RAG.py` | RAG component — vector + BM25 retrieval + reranking |
| `RAGManager.py` | Multi-collection vector store manager |

### Agent Workflow (LangGraph State Machine)

The graph flows through five nodes, with optional re-iteration:

```
[planning_node] → [retrieval_node] → [tool_execution_node] → [synthesis_node] → [validation_node]
                        ↑_________________________incomplete (up to max_iterations)___|
```

- **planning**: Decomposes the user query into sub-queries; selects `quick` or `planning` mode
- **retrieval**: Parallel async vector retrieval for all sub-queries
- **tool_execution**: Calls real-time external tools (stock price, IPO info, etc.)
- **synthesis**: Parallel sub-answer generation, then final answer synthesis
- **validation**: Checks completeness; loops back to retrieval if `missing_info` is identified

### Two Operating Modes

- **`quick`**: Simple decomposition, fast retrieval
- **`planning`**: Deep multi-angle analysis (max_iterations=1 currently)

### AgentState Fields

All state flows through `AgentState` (TypedDict): `original_query`, `mode`, `sub_queries`, `sub_query_contexts`, `tool_results`, `sub_answers`, `final_answer`, `is_complete`, `missing_info`, `iteration`.

### API (`deploy/app.py`)

- `POST /chat/stream` — SSE streaming; real-time agent execution events
- `POST /chat` — Synchronous; returns final answer only

### Performance

Retrieval and sub-answer generation both use `asyncio.gather` for parallelism. The FastAPI server streams agent progress via SSE to the frontend in `deploy/frontend/`.
