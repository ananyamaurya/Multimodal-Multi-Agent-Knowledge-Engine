# Technical Documentation

This document explains the internal mechanisms of the Multi-Agent Knowledge Engine.

## System Architecture

The application is split into a **React Frontend** (Vite) and a **FastAPI Python Backend**. The backend handles document indexing and orchestrates the AI agents using LangChain and LangGraph.

### 1. Hybrid Retrieval (RAG) Pipeline
When the backend starts, it runs a background thread to build the vector store (`app.rag.pageindex.build_page_index`):
1. **Chunking**: Documents (PDFs, Markdown) in `docs_md/` are split into 1000-character chunks with a 200-character overlap using `RecursiveCharacterTextSplitter`.
2. **Ensemble Retriever**: It initializes two retrievers:
   - **BM25**: For exact keyword matches.
   - **FAISS**: For semantic vector search, using HuggingFace's `BAAI/bge-small-en-v1.5` embedding model.
3. **Persistence**: The FAISS index is saved locally to `docs_md/faiss_index/` to drastically reduce startup times on subsequent runs.
4. **Cross-Encoder Reranking**: Using a `ContextualCompressionRetriever`, the system pulls the top 15 results from both BM25 and FAISS, then uses `cross-encoder/ms-marco-MiniLM-L-6-v2` to re-score and select the top 5 most relevant chunks. This ensures the prompt stays within strict LLM token limits while maximizing accuracy.

### 2. LangGraph Multi-Agent Workflow
Instead of a standard linear prompt, queries are routed through a state machine (`app.agent_graph.agent_workflow`):

- **AgentState**: A shared dictionary holding `chat_history`, `query`, `uploaded_files`, and `rag_docs`.
- **Planner Node**: The entry point. A lightweight LLM call analyzes the user's intent and categorizes it as `CODING`, `REASONING`, or `CHAT`.
- **RAG Node**: If the Planner detects the need for domain knowledge (Coding/Reasoning), it invokes the `ContextualCompressionRetriever` and adds the results to the state.
- **Chat Node**: Bypasses RAG entirely for simple greetings or universal requests (e.g., math, time).
- **Reasoning Node**: Specialized for conceptual domain questions. Strictly instructed to *only* use the RAG context and to refuse if the information is missing.
- **Coding Node**: Specialized for writing ES4 JavaScript against the provided API documents. It will synthesize new code based *only* on the documented functions.

### 3. Multimodal File Handling
The system supports session-based file uploads (`POST /sessions/{session_id}/upload`). 
- **Text Files**: Directly decoded and injected into the AgentState.
- **Images**: Encoded in `base64` and passed to the LLM. If the underlying model (e.g., Gemma 31B) supports vision, it will analyze the image context alongside the RAG context to form a response.
