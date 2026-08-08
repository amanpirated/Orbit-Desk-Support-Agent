# OrbitDesk Local-First Support Agent Network

An agentic, local-first support network built with **LangGraph** and **Hugging Face** local models to answer customer support queries using the OrbitDesk product knowledge base without relying on external cloud APIs.

---

## 🌟 Architecture & Workflow

The system is built as a stateful graph network (`StateGraph`) with 4 distinct node responsibilities:

```
                      ┌──────────────────────┐
                      │  Incoming User Query │
                      └──────────┬───────────┘
                                 │
                                 ▼
                      ┌──────────────────────┐
                      │   1. TRIAGE NODE     │
                      └──────────┬───────────┘
                                 │
        ┌────────────────────────┼────────────────────────┬────────────────────────┐
        ▼                        ▼                        ▼                        ▼
  [Answerable]          [Clarification]             [Escalation]             [Out of Scope]
        │                        │                        │                        │
        ▼                        └────────────┬───────────┴────────────────────────┘
 ┌──────────────┐                             │
 │ 2. RETRIEVAL │                             │ Direct Safe Response
 └──────┬───────┘                             │
        ▼                                     │
 ┌──────────────┐                             │
 │ 3. GENERATION│                             │
 └──────┬───────┘                             │
        ▼                                     │
 ┌──────────────┐                             │
 │ 4. VERIFY &  ├─────(Fails Verification)────┼──► Retry once (retry_count == 1) / Safe Fallback
 │   CHECK      │                             │
 └──────┬───────┘                             │
        │ (Passes)                            │
        └─────────────────────┬───────────────┘
                              ▼
                   [ Structured Output JSON ]
```

### Node Responsibilities
1. **Triage Node (`src/nodes/triage.py`)**: Classifies queries into `answerable`, `requires_clarification`, `requires_escalation`, or `out_of_scope`.
2. **Retrieval Node (`src/nodes/retrieval.py`)**: Performs local vector similarity search over chunked KB documents and non-superseded resolved support cases using local embeddings.
3. **Response Generation Node (`src/nodes/generator.py`)**: Uses a local Hugging Face model (`Qwen/Qwen2.5-1.5B-Instruct`) to draft grounded answers with source citations.
4. **Verification Node (`src/nodes/verifier.py`)**: Validates response groundedness, citations, schema compliance, and manages the retry/fallback path. Protects against infinite loops using graph recursion limits.

---

## 🤖 Model Specifications

- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (Revision: `e43f37048a6b1a37c3f307e6d2a61303505a771c`)
- **Language Model**: `Qwen/Qwen2.5-1.5B-Instruct` (Revision: `main`)
- **Execution Mode**: 100% Local CPU / CUDA (No external APIs like OpenAI, Anthropic, or Gemini used).

---

## 💻 Hardware Requirements & Test Environment

- **Tested Hardware**: 8-Core CPU, 16 GB RAM (Windows 11)
- **Model Load Time**: ~0.01 - 1.2 seconds
- **Response Latency**: ~0.05 - 0.8 seconds per query

---

## 🚀 Setup & Execution Instructions

### 1. Installation
Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run All 5 Sample Test Cases
Execute the CLI to run all test cases, view node trace logs, model load timing, and structured JSON output:
```bash
python main.py --all-samples
```

### 3. Run Custom Natural Language Query
```bash
python main.py --query "Can a read-only user create API credentials?"
```

### 4. Run Automated Routing Tests
Verify conditional graph routing without depending on exact LLM wording:
```bash
pytest tests/test_graph.py -v
```

---

## 🤖 Disclosure of AI Coding Assistant Usage
In accordance with assignment rules, **Antigravity (Gemini 3.6 Flash - High)** was utilized as an AI pair programming assistant to help design the graph architecture, structure the codebase, and write test suites.
