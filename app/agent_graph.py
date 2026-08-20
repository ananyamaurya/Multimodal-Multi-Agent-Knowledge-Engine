import logging
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from app.llm import llm

logger = logging.getLogger(__name__)

class AgentState(TypedDict):
    session_id: str
    chat_history: List[Dict[str, Any]]
    query: str
    uploaded_files: List[Dict[str, Any]] 
    rag_docs: List[str]
    decision: str
    final_response: str
    retriever: Any

# --- NODES ---

def planner_node(state: AgentState):
    """Decides if the query needs Code, Reasoning, or just basic Chat."""
    query = state["query"]
    
    logger.info("Planner Agent analyzing query...")
    
    prompt = f"""You are an intelligent routing agent. Analyze the user's query and decide the next step.
You have 3 options:
- "CODING": If the query asks for code, scripts, implementation details, functions, or programming examples.
- "CHAT": If the query is a basic greeting (e.g. 'hello', 'hi'), or asks for basic universal info (e.g. current time, date, time conversions, math).
- "REASONING": For all other domain-specific questions, explanations, marketing concepts, and general questions about the system or uploaded files.

User Query: "{query}"

Respond with exactly ONE word from the options above (CODING, CHAT, or REASONING). Nothing else."""

    response = llm.invoke([HumanMessage(content=prompt)]).content.strip().upper()
    
    # Fallback parsing
    if "CODING" in response:
        decision = "CODING"
    elif "CHAT" in response:
        decision = "CHAT"
    else:
        decision = "REASONING"
        
    logger.info(f"Planner decision: {decision}")
    return {"decision": decision}

def rag_node(state: AgentState):
    """Retrieves documents from the vector store."""
    query = state["query"]
    retriever = state.get("retriever")
    
    logger.info(f"RAG Agent retrieving documents for: {query[:50]}...")
    if retriever:
        docs = retriever.invoke(query)
        context_parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get('source_file', doc.metadata.get('source', 'Unknown'))
            page = doc.metadata.get('page_num', doc.metadata.get('page', '?'))
            
            if '/' in str(source):
                source = source.split('/')[-1]
            elif '\\' in str(source):
                source = source.split('\\')[-1]
                
            context_parts.append(f"[Document {i} - {source}, Page {page}]\n{doc.page_content}")
            
        return {"rag_docs": context_parts}
    else:
        logger.warning("RAG retriever is not ready.")
        return {"rag_docs": []}

def format_context(rag_docs: List[str], files: List[Dict[str, Any]], query: str) -> List[Any]:
    """Helper to build context messages (RAG + Images)"""
    system_content = ""
    
    if rag_docs:
        system_content += "CONTEXT FROM DOCUMENTS:\n"
        system_content += "\n\n---\n\n".join(rag_docs) + "\n\n"
        
    image_messages = []
    if files:
        system_content += "UPLOADED FILE CONTEXT:\n"
        for f in files:
            if f["type"].startswith("image/"):
                image_messages.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{f['type']};base64,{f['content']}"}
                })
            else:
                system_content += f"--- {f['filename']} ---\n{f['content']}\n\n"
                
    messages = [SystemMessage(content=system_content)] if system_content else []
    
    if image_messages:
        messages.append(HumanMessage(content=[{"type": "text", "text": query}] + image_messages))
    else:
        messages.append(HumanMessage(content=query))
        
    return messages

def reasoning_node(state: AgentState):
    """Answers conceptual questions strictly based on context."""
    logger.info("Reasoning Agent crafting response...")
    
    system_prompt = SystemMessage(content="""You are an expert Reasoning Agent.
INSTRUCTIONS:
1. You MUST answer the user's question strictly using the provided CONTEXT FROM DOCUMENTS or UPLOADED FILE CONTEXT.
2. If the context does not contain the answer, you MUST say: "No information available in provided doc during training." Do not make up answers.
3. CRITICAL: DO NOT provide any code snippets. Keep your response strictly text-based and conceptual.
""")
    
    context_msgs = format_context(state.get("rag_docs", []), state.get("uploaded_files", []), state["query"])
    messages = [system_prompt] + context_msgs
    
    response = llm.invoke(messages)
    return {"final_response": response.content}

def coding_node(state: AgentState):
    """Provides code strictly based on context."""
    logger.info("Coding Agent crafting response...")
    
    system_prompt = SystemMessage(content="""You are an expert Coding Agent for Adobe Campaign Classic.
INSTRUCTIONS:
1. Write the requested code to solve the user's problem.
2. Use the provided CONTEXT FROM DOCUMENTS to guide your syntax and understand the API.
3. If the exact solution is not in the context, you MUST use your expert general knowledge of Adobe Campaign Classic to write the code. DO NOT refuse to answer just because the exact snippet is missing from the context.
4. ALL code MUST use ES4 syntax and Adobe Campaign Classic JSAPI functions (like xtk.queryDef, NLWS).
5. Do not use modern JS (No let/const, arrow functions, async/await).
6. Do not use console.log(), use logInfo(), logWarning(), logError() instead.
""")
    
    context_msgs = format_context(state.get("rag_docs", []), state.get("uploaded_files", []), state["query"])
    messages = [system_prompt] + context_msgs
    
    response = llm.invoke(messages)
    return {"final_response": response.content}

def chat_node(state: AgentState):
    """Handles basic greetings and universal info."""
    logger.info("Chat Agent crafting response...")
    
    system_prompt = SystemMessage(content="""You are a helpful AI assistant.
Answer the user's basic greeting or universal question (like current time, time conversions, or math).
Be polite and concise. DO NOT generate code or answer domain-specific questions here.""")
    
    messages = [system_prompt, HumanMessage(content=state["query"])]
    response = llm.invoke(messages)
    return {"final_response": response.content}

# --- EDGES ---

def route_after_planner(state: AgentState):
    decision = state.get("decision", "CHAT")
    if decision == "CHAT":
        return "chat"
    return "rag"

def route_after_rag(state: AgentState):
    decision = state.get("decision", "REASONING")
    if decision == "CODING":
        return "coding"
    return "reasoning"

# --- GRAPH BUILDER ---

def create_agent_graph():
    workflow = StateGraph(AgentState)
    
    workflow.add_node("planner", planner_node)
    workflow.add_node("rag", rag_node)
    workflow.add_node("reasoning", reasoning_node)
    workflow.add_node("coding", coding_node)
    workflow.add_node("chat", chat_node)
    
    workflow.set_entry_point("planner")
    
    workflow.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "chat": "chat",
            "rag": "rag"
        }
    )
    
    workflow.add_conditional_edges(
        "rag",
        route_after_rag,
        {
            "reasoning": "reasoning",
            "coding": "coding"
        }
    )
    
    workflow.add_edge("chat", END)
    workflow.add_edge("reasoning", END)
    workflow.add_edge("coding", END)
    
    return workflow.compile()

# Instantiate the compiled graph
agent_workflow = create_agent_graph()
