from langchain_community.chat_models import ChatOllama
import os

# Add support for Cloud API Key if using a hosted Ollama service
api_key = os.environ.get("OLLAMA_API_KEY")
headers = {"Authorization": f"Bearer {api_key}"} if api_key else None

llm = ChatOllama(
    model="gemma4:31b-cloud",
    base_url=os.environ.get("OLLAMA_BASE_URL"),
    headers=headers,
    temperature=0.0,
    num_ctx=8192,      # Context window (input + output tokens)
    num_predict=2048   # Max output tokens
)
