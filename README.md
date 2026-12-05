# Offline Enterprise RAG Agent 🔒

A local, privacy-first AI agent designed for enterprise environments where data security is critical. This project demonstrates a fully offline Retrieval-Augmented Generation (RAG) pipeline with custom tool calling, stateful memory, strict security guardrails, and an empirical retrieval + latency evaluation suite.

**Zero data leaves the network.** Everything runs 100% locally using Ollama (`llama3.2` + `nomic-embed-text`), ChromaDB, Okapi BM25, and a local ONNX cross-encoder re-ranker (`FlashRank`).

## 🚀 Key Features

*   **Multi-step Orchestration:** Uses LangChain to orchestrate document retrieval, tool execution, and final grounded generation.
*   **Tool Use:** Equipped with custom tools (`search_company_policy`, `calculate_hours`) so the LLM autonomously decides when to query policy documents versus when to use conversational memory.
*   **Conversational Memory:** Maintains a stateful `chat_history` context window for follow-up questions.
*   **Security Guardrails:** Strict system prompting prevents hallucinations and blocks out-of-scope queries not grounded in internal documents.
*   **Hybrid Retrieval + Cross-Encoder Re-Ranking:** Evaluates dense vector search (`nomic-embed-text`), sparse keyword search (Okapi BM25), Reciprocal Rank Fusion (RRF), and local ONNX cross-encoder re-ranking (`ms-marco-MiniLM-L-12-v2` via FlashRank).

## 🛠️ Tech Stack
*   **Language:** Python
*   **Framework:** LangChain
*   **Local LLM:** `llama3.2` (via Ollama)
*   **Local Embeddings:** `nomic-embed-text` (via Ollama)
*   **Re-Ranker:** `FlashRank` (`ms-marco-MiniLM-L-12-v2`, local ONNX Runtime)
*   **Vector Database:** ChromaDB (In-memory) + Pure-Python Okapi BM25

## 📊 Retrieval & Latency Evaluation Benchmark

Evaluated on **28 test questions** (`eval_dataset.json`) across **8 internal enterprise policy documents** (`docs/`) covering semantic queries, paraphrases, exact policy/error codes (`ERR-AUTH-403`, `EXP-FORM-12`, `INC-PM-04`), and cross-document overlaps.

*   **Doc Hit@1 / Doc MRR:** Whether the top-ranked chunk comes from the correct source document.
*   **Fact Hit@1 / Fact MRR:** Whether the top-ranked chunk actually contains the exact answer fact.

| Chunk Size (Overlap) | Chunks | Retriever | Doc Hit@1 | Doc MRR | Fact Hit@1 | Fact MRR | Avg Retrieval Latency |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **200** (30) | 98 | Vector (`nomic-embed-text`) | 96.4% | 0.982 | 50.0% | 0.693 | 89.1 ms |
| **200** (30) | 98 | BM25 (Okapi) | 89.3% | 0.905 | 50.0% | 0.574 | 0.5 ms |
| **200** (30) | 98 | Hybrid Vector+BM25 (RRF) | 92.9% | 0.964 | 46.4% | 0.652 | 92.3 ms |
| **200** (30) | 98 | Hybrid + FlashRank Rerank | 100.0% | 1.000 | 64.3% | 0.762 | 417.8 ms |
| **500** (50) | 30 | Vector (`nomic-embed-text`) | 96.4% | 0.982 | 89.3% | 0.946 | 142.2 ms |
| **500** (50) | 30 | BM25 (Okapi) | 92.9% | 0.946 | 82.1% | 0.869 | 0.3 ms |
| **500** (50) | 30 | Hybrid Vector+BM25 (RRF) | 92.9% | 0.964 | 82.1% | 0.896 | 142.0 ms |
| **500** (50) | 30 | **Hybrid + FlashRank Rerank** | **100.0%** | **1.000** | **96.4%** | **0.982** | **655.2 ms** |
| **1000** (100) | 15 | Vector (`nomic-embed-text`) | 92.9% | 0.946 | 92.9% | 0.929 | 122.4 ms |
| **1000** (100) | 15 | BM25 (Okapi) | 89.3% | 0.929 | 82.1% | 0.875 | 0.2 ms |
| **1000** (100) | 15 | Hybrid Vector+BM25 (RRF) | 89.3% | 0.935 | 85.7% | 0.896 | 137.1 ms |
| **1000** (100) | 15 | Hybrid + FlashRank Rerank | 100.0% | 1.000 | 100.0% | 1.000 | 1432.4 ms |

**End-to-End RAG + `llama3.2` Generation Latency (n=5):** `30,417.7 ms` avg (`30,085.8 ms` median).

### Key Engineering Findings
1.  **Chunk Size Trade-off:** `chunk_size=200` severed policy codes from their answers (50.0% Fact Hit@1 despite 96.4% Doc Hit@1). Increasing to `chunk_size=500` raised Vector Fact Hit@1 to **89.3%** (+39.3 pp). At `chunk_size=1000`, dense embeddings got diluted across unrelated sections (completely missing Q24 on Day-1 database access).
2.  **Why Hybrid RRF Needed a Re-Ranker:** Unweighted RRF (`Vector + BM25`) recovered exact-term misses in 1000-char chunks (Q24), but degraded paraphrased queries (`"thumb drive"` vs. `"USB flash drives"`, `"text-message"` vs. `"SMS-based 2FA"`) because literal BM25 false positives received equal RRF weight.
3.  **Cross-Encoder Re-Ranking Impact:** Adding local ONNX re-ranking (`FlashRank`) resolved the RRF synonym penalty, lifting `chunk_size=500` to **100.0% Doc Hit@1** and **96.4% Fact Hit@1 (0.982 MRR)** in **655.2 ms** (2.2x faster than re-ranking 1000-char chunks at 1,432 ms).

## 💻 How to Run Locally

1. Install Ollama and pull the required local models:
   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```
2. Install Python dependencies:
   ```bash
   pip install langchain langchain-chroma langchain-ollama langchain-text-splitters flashrank pypdf
   ```
3. Run the interactive agent:
   ```bash
   python agent.py
   ```
4. Run the retrieval & latency evaluation benchmark:
   ```bash
   python eval_rag.py
   ```
