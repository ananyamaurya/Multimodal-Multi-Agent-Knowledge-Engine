# Multi-Agent Knowledge Engine

An advanced, multimodal Retrieval-Augmented Generation (RAG) platform powered by **LangGraph**, **FastAPI**, **React**, and local AI models (via Ollama). This system creates highly specialized AI agents that route, reason, and code based on private documentation while strictly preventing hallucination.

## Features
- **Multi-Agent Architecture**: Built with LangGraph. Employs a dynamic Planner agent that routes queries to specialized sub-agents (Reasoning, Coding, Chat).
- **Strict RAG Grounding**: Agents are hard-coded to refuse answering questions outside the scope of your private knowledge base.
- **Multimodal File Support**: Upload PDFs, Markdown, and Images directly through the React UI. Uses vision-capable models (e.g., Gemma4:31b) to analyze images within context.
- **Hybrid Retrieval**: Combines exact keyword matching (BM25) with semantic vector search (FAISS + HuggingFace) to retrieve relevant document chunks instantly.
- **Dockerized**: Full-stack application containerized for seamless deployment.

## Getting Started

### Prerequisites
- [Docker & Docker Compose](https://www.docker.com/)
- [Ollama](https://ollama.ai/) installed locally or a hosted cloud URL.

### Setup
1. **Add your documents**: Place any Markdown or PDF files you want the bot to learn from inside the `docs_md/` directory.
2. **Environment variables**: If you use a cloud-hosted Ollama, supply your API key and URL in your terminal before building:
   ```bash
   export OLLAMA_BASE_URL="https://your-cloud-ollama.com"
   export OLLAMA_API_KEY="your_api_key_here"
   ```
3. **Run the application**:
   ```bash
   docker compose up --build
   ```
4. Access the UI at `http://localhost:8000/ui/`.

## Architecture Details
See [DOCUMENTATION.md](./DOCUMENTATION.md) for a deep dive into how the LangGraph state machine and hybrid retrieval pipelines are implemented.

## License
MIT License. See [LICENSE](./LICENSE) for details.
