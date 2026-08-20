from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.rag.loader import load_documents
from app.rag.pageindex import build_page_index
from app.agent_graph import agent_workflow, AgentState
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime
import logging
import threading
import json
import os
import uuid
import base64

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Single Model RAG API")

# CORS middleware for React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# RAG state
page_index_retriever = None
rag_building = False
rag_build_lock = threading.Lock()

# Session persistence
SESSIONS_FILE = os.environ.get("SESSIONS_FILE", "/data/sessions.json")
sessions_lock = threading.Lock()

def load_sessions():
    """Load sessions from JSON file"""
    try:
        if os.path.exists(SESSIONS_FILE):
            with open(SESSIONS_FILE, 'r') as f:
                return json.load(f)
    except Exception as e:
        logger.error(f"Error loading sessions: {e}")
    return {}

def save_sessions(sessions: dict):
    """Save sessions to JSON file"""
    try:
        os.makedirs(os.path.dirname(SESSIONS_FILE), exist_ok=True)
        with open(SESSIONS_FILE, 'w') as f:
            json.dump(sessions, f, indent=2, default=str)
    except Exception as e:
        logger.error(f"Error saving sessions: {e}")

# Load sessions at startup
sessions = load_sessions()

# Pydantic models
class Message(BaseModel):
    role: str  # "user" or "assistant"
    content: str
    timestamp: str

class Session(BaseModel):
    id: str
    name: str
    created_at: str
    messages: List[Message]

class CreateSessionRequest(BaseModel):
    name: Optional[str] = None

class QueryRequest(BaseModel):
    query: str

def build_rag_background():
    """Build the RAG index in the background"""
    global page_index_retriever, rag_building
    
    with rag_build_lock:
        if page_index_retriever is not None or rag_building:
            return
        rag_building = True
    
    try:
        logger.info("Building RAG page index in background...")
        docs_path = os.environ.get("DOCS_PATH", "docs_md")
        logger.info(f"Loading documents from: {docs_path}")
        docs = load_documents(docs_path)
        logger.info(f"Loaded {len(docs)} pages")
        
        logger.info("Building page index retriever...")
        retriever = build_page_index(docs)
        
        with rag_build_lock:
            page_index_retriever = retriever
            logger.info("RAG page index built successfully and ready for queries!")
    except Exception as e:
        logger.error(f"Error building RAG index: {e}", exc_info=True)
    finally:
        with rag_build_lock:
            rag_building = False

# ==================== API Endpoints ====================

@app.get("/")
def health_check():
    """Health check endpoint"""
    with rag_build_lock:
        is_ready = page_index_retriever is not None
        is_building = rag_building
    
    return {
        "status": "healthy",
        "message": "Single Model RAG API is running",
        "graph_ready": is_ready,
        "graph_building": is_building
    }

@app.get("/sessions")
def list_sessions():
    """List all chat sessions"""
    with sessions_lock:
        session_list = []
        for sid, data in sessions.items():
            session_list.append({
                "id": sid,
                "name": data.get("name", f"Chat {sid[:8]}"),
                "created_at": data.get("created_at", ""),
                "message_count": len(data.get("messages", []))
            })
    return {"sessions": sorted(session_list, key=lambda x: x["created_at"], reverse=True)}

@app.post("/sessions")
def create_session(request: CreateSessionRequest = None):
    """Create a new chat session"""
    session_id = str(uuid.uuid4())
    now = datetime.now().isoformat()
    
    session_data = {
        "name": request.name if request and request.name else f"Chat {session_id[:8]}",
        "created_at": now,
        "messages": [],
        "chat_history": [],
        "uploaded_files": []
    }
    
    with sessions_lock:
        sessions[session_id] = session_data
        save_sessions(sessions)
    
    logger.info(f"Created new session: {session_id}")
    return {"id": session_id, **session_data}

@app.get("/sessions/{session_id}")
def get_session(session_id: str):
    """Get a specific session with its history"""
    with sessions_lock:
        if session_id not in sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"id": session_id, **sessions[session_id]}

@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    """Delete a chat session"""
    with sessions_lock:
        if session_id not in sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        del sessions[session_id]
        save_sessions(sessions)
    
    logger.info(f"Deleted session: {session_id}")
    return {"message": "Session deleted", "id": session_id}

@app.post("/sessions/{session_id}/upload")
async def upload_file(session_id: str, file: UploadFile = File(...)):
    """Upload a file to a session"""
    with sessions_lock:
        if session_id not in sessions:
            sessions[session_id] = {
                "name": f"Chat {session_id[:8]}",
                "created_at": datetime.now().isoformat(),
                "messages": [],
                "chat_history": [],
                "uploaded_files": []
            }
            
    content = await file.read()
    
    file_data = {
        "filename": file.filename,
        "type": file.content_type
    }
    
    if file.content_type and file.content_type.startswith("image/"):
        file_data["content"] = base64.b64encode(content).decode("utf-8")
    else:
        file_data["content"] = content.decode("utf-8", errors="ignore")
        
    with sessions_lock:
        if "uploaded_files" not in sessions[session_id]:
            sessions[session_id]["uploaded_files"] = []
        sessions[session_id]["uploaded_files"].append(file_data)
        
        sys_msg = {
            "role": "assistant",
            "content": f"✅ Uploaded file: **{file.filename}**",
            "timestamp": datetime.now().isoformat()
        }
        sessions[session_id]["messages"].append(sys_msg)
        save_sessions(sessions)
        
    return {"message": "File uploaded successfully", "filename": file.filename}


@app.post("/sessions/{session_id}/query")
def query(session_id: str, request: QueryRequest):
    """Send a query to the Multi-Agent backend"""
    logger.info(f"Received query from session {session_id}: {request.query}")
    
    # Check if RAG is ready
    with rag_build_lock:
        current_retriever = page_index_retriever
        is_building = rag_building
    
    if current_retriever is None:
        if is_building:
            raise HTTPException(
                status_code=503,
                detail="RAG index is still building. Please try again in a few moments."
            )
        else:
            raise HTTPException(
                status_code=503,
                detail="RAG index failed to build. Check server logs."
            )
    
    # Get or create session
    with sessions_lock:
        if session_id not in sessions:
            sessions[session_id] = {
                "name": f"Chat {session_id[:8]}",
                "created_at": datetime.now().isoformat(),
                "messages": [],
                "chat_history": [],
                "uploaded_files": []
            }
        
        session = sessions[session_id]
        history = session.get("chat_history", [])
        files = session.get("uploaded_files", [])
    
    # Add user message
    user_message = {
        "role": "user",
        "content": request.query,
        "timestamp": datetime.now().isoformat()
    }
    
    with sessions_lock:
        sessions[session_id]["messages"].append(user_message)
        sessions[session_id]["chat_history"].append({"role": "user", "content": request.query, "type": "human"})
        save_sessions(sessions)
    
    # Initialize Multi-Agent Graph State
    state: AgentState = {
        "session_id": session_id,
        "chat_history": history,
        "query": request.query,
        "uploaded_files": files,
        "rag_docs": [],
        "decision": "",
        "final_response": "",
        "retriever": current_retriever
    }
    
    # Invoke LangGraph Multi-Agent Workflow
    logger.info("Invoking Multi-Agent Graph Workflow...")
    result = agent_workflow.invoke(state)
    response_text = result.get("final_response", "Sorry, an error occurred in the agent workflow.")
    logger.info(f"Graph execution finished with decision: {result.get('decision')}")
    
    # Add assistant message
    assistant_message = {
        "role": "assistant",
        "content": response_text,
        "timestamp": datetime.now().isoformat()
    }
    
    # Update session
    with sessions_lock:
        sessions[session_id]["messages"].append(assistant_message)
        sessions[session_id]["chat_history"].append({"role": "assistant", "content": response_text, "type": "ai"})
        save_sessions(sessions)
    
    logger.info(f"Query processed successfully for session {session_id}")
    return {
        "response": response_text,
        "user_message": user_message,
        "assistant_message": assistant_message
    }

# Legacy endpoint for backwards compatibility
@app.post("/query")
def legacy_query(session_id: str, q: str):
    """Legacy query endpoint"""
    return query(session_id, QueryRequest(query=q))

# ==================== Static Files & UI ====================

# Mount static files if directory exists
static_dir = "/app/static"
if os.path.exists(static_dir):
    app.mount("/ui", StaticFiles(directory=static_dir, html=True), name="static")
    logger.info(f"Serving static files from {static_dir}")

@app.on_event("startup")
async def startup_event():
    logger.info("FastAPI application starting up...")
    logger.info("API is ready to receive requests!")
    logger.info("Starting RAG build in background thread...")
    
    # Start building RAG in background thread
    build_thread = threading.Thread(target=build_rag_background, daemon=True)
    build_thread.start()
