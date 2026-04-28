# DHL DSPy Assistant

A modular LLM-powered question-answering system built with DSPy, combining hybrid retrieval (BM25 + vector search), tool-augmented reasoning, and structured experimentation.

---

## Overview

This system answers user questions over DHL Progress Report on Sustainability using:

- Document retrieval (BM25 + vector database)
- Rank fusion (Reciprocal Rank Fusion - RRF)
- DSPy orchestration with Chain-of-Thought reasoning
- Tool-augmented ReAct agent


---

## Architecture

```
User Question
      │
      ▼
DSPy Orchestrator Agent
(Signature + ChainOfThought)
      │
      ▼
Tool Selection (ReAct-style)
      │
 ┌────┼──────────────┐
 ▼    ▼              ▼
BM25  ChromaDB     Tavily
      Retriever     Web Search
   │        │
   └───┬────┘
       ▼
Rank Fusion (RRF)
       │
       ▼
DSPy Generator (Groq LLM)
       │
       ▼
Structured Answer + Citations
       │
       ▼
MLflow Logging
```

---

## Features

- Hybrid retrieval combining lexical and semantic search
- Rank fusion for improved retrieval performance
- Tool-based reasoning using a ReAct-style agent
- Modular DSPy signatures for flexible prompting
- Structured outputs with source attribution
- Designed for extensibility and experimentation

---

## Project Structure

```
dhl-dspy-assistant/
├── data/
│   └── dhl_report.pdf
├── src/
│   ├── ingestion.py
│   ├── retrievers/
│   │   ├── bm25_retriever.py
│   │   ├── vector_retriever.py
│   │   └── rank_fusion.py
│   ├── tools/
│   │   ├── doc_tool.py
│   │   ├── web_search_tool.py
│   │   └── tool_registry.py
│   ├── signatures/
│   │   ├── qa_signature.py
│   │   └── agent_signature.py
│   ├── agent.py
│   ├── optimizer.py
│   └── tracking.py
├── notebooks/
│   └── experiment.ipynb
├── golden_dataset.json
└── README.md
```

---

## Development Phases

### Phase 1 — Atomic Foundation
- PDF ingestion and chunking
- Basic QA pipeline with DSPy
- Initial experiment logging

### Phase 2 — Retrieval Layer
- BM25 retriever implementation
- ChromaDB vector retriever
- Reciprocal Rank Fusion (RRF)

### Phase 3 — Multi-Interaction and Tools
- Chain-of-Thought reasoning
- ReAct-style agent with tool selection
- Integration of document retrieval and web search tools
- Tracking of tool usage

### Phase 4 — Optimization (COMING SOON)
- DSPy optimizers such as BootstrapFewShot and MIPROv2
- Evaluation using a curated dataset
- Prompt and pipeline optimization

---

## Future Improvements

- Add evaluation pipeline with golden dataset.
- Fix MLflow bug.
- UI (Streamlit or FastAPI)
