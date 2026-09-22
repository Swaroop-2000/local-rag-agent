# Offline Enterprise RAG Agent 🔒

A local, privacy-first AI agent designed for enterprise environments where data security is critical. This project demonstrates a fully offline Retrieval-Augmented Generation (RAG) pipeline with strict security guardrails.

**Zero data leaves the network.** This project runs 100% locally using local LLMs and local embedding models.

## 🚀 Key Features

This project was built to explore the core pillars of agentic workflows:

*   **Multi-step Orchestration:** Uses LangChain to orchestrate the pipeline from document retrieval to tool execution and final generation.
*   **Tool Use:** The agent is equipped with custom tools (e.g., `search_company_policy` and `calculate_hours`). The LLM autonomously decides when to trigger a tool versus when to rely on conversational memory.
*   **Conversational Memory:** Maintains a stateful `chat_history` context window, allowing users to ask follow-up questions without losing context.
*   **Security Guardrails:** Implemented strict System Prompting to prevent hallucinations and data leaks. The agent is explicitly locked down to refuse out-of-scope questions (e.g., external knowledge or confidential data not present in the vector store).

## 🛠️ Tech Stack
*   **Language:** Python
*   **Framework:** LangChain
*   **Local LLM:** `llama3.2` (via Ollama)
*   **Local Embeddings:** `nomic-embed-text`
*   **Vector Database:** ChromaDB (In-memory)

## 💻 How to Run Locally

1. Install Ollama and pull the required local models:
   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```
2. Install Python dependencies:
   ```bash
   pip install langchain langchain-chroma langchain-ollama pypdf
   ```
3. Run the agent:
   ```bash
   python agent.py
   ```
