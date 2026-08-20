import { useState, useEffect, useRef } from 'react'
import ReactMarkdown from 'react-markdown'
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter'
import { vscDarkPlus } from 'react-syntax-highlighter/dist/esm/styles/prism'
import remarkGfm from 'remark-gfm'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

function App() {
  const [sessions, setSessions] = useState([])
  const [currentSessionId, setCurrentSessionId] = useState(null)
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [systemStatus, setSystemStatus] = useState({ graph_ready: false, graph_building: true })
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [copiedCode, setCopiedCode] = useState(null)
  const messagesEndRef = useRef(null)
  const fileInputRef = useRef(null)

  // Track active session ID for async operations
  const activeSessionRef = useRef(null)

  // Scroll to bottom when messages change
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  // Fetch system status
  useEffect(() => {
    const checkStatus = async () => {
      try {
        const res = await fetch(`${API_URL}/`)
        const data = await res.json()
        setSystemStatus(data)
      } catch (err) {
        console.error('Failed to fetch status:', err)
      }
    }
    checkStatus()
    const interval = setInterval(checkStatus, 5000)
    return () => clearInterval(interval)
  }, [])

  // Fetch sessions
  useEffect(() => {
    const init = async () => {
      const allSessions = await fetchSessions()
      const savedSession = localStorage.getItem('currentSessionId')
      if (savedSession && allSessions.find(s => s.id === savedSession)) {
        loadSession(savedSession)
      } else if (allSessions.length > 0) {
        loadSession(allSessions[0].id)
      }
    }
    init()
  }, [])

  const fetchSessions = async () => {
    try {
      const res = await fetch(`${API_URL}/sessions`)
      const data = await res.json()
      setSessions(data.sessions || [])
      return data.sessions || []
    } catch (err) {
      console.error('Failed to fetch sessions:', err)
      return []
    }
  }

  // Load session messages
  const loadSession = async (sessionId) => {
    setCurrentSessionId(sessionId)
    localStorage.setItem('currentSessionId', sessionId)
    activeSessionRef.current = sessionId
    setLoading(false) // Reset loading state when switching
    try {
      const res = await fetch(`${API_URL}/sessions/${sessionId}`)
      const data = await res.json()
      // Only update if we are still on the same session
      if (activeSessionRef.current === sessionId) {
        setMessages(data.messages || [])
      }
    } catch (err) {
      console.error('Failed to load session:', err)
      if (activeSessionRef.current === sessionId) {
        setMessages([])
      }
    }
  }

  // Create new session
  const createSession = async () => {
    try {
      const res = await fetch(`${API_URL}/sessions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({})
      })
      const data = await res.json()
      await fetchSessions()
      loadSession(data.id)
    } catch (err) {
      console.error('Failed to create session:', err)
    }
  }

  // Delete session
  const deleteSession = async (sessionId, e) => {
    e.stopPropagation()
    if (!confirm('Delete this chat?')) return
    try {
      await fetch(`${API_URL}/sessions/${sessionId}`, { method: 'DELETE' })
      await fetchSessions()
      if (currentSessionId === sessionId) {
        setCurrentSessionId(null)
        localStorage.removeItem('currentSessionId')
        activeSessionRef.current = null
        setMessages([])
      }
    } catch (err) {
      console.error('Failed to delete session:', err)
    }
  }

  // Send message
  const sendMessage = async (e) => {
    e.preventDefault()
    if (!input.trim() || loading) return

    if (!currentSessionId) {
      // Create a new session first
      try {
        const res = await fetch(`${API_URL}/sessions`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({})
        })
        const data = await res.json()
        setCurrentSessionId(data.id)
        localStorage.setItem('currentSessionId', data.id)
        activeSessionRef.current = data.id
        await fetchSessions()
        await sendQuery(data.id, input.trim())
      } catch (err) {
        console.error('Failed to create session:', err)
      }
    } else {
      await sendQuery(currentSessionId, input.trim())
    }
  }

  const sendQuery = async (sessionId, query) => {
    const userMessage = {
      role: 'user',
      content: query,
      timestamp: new Date().toISOString()
    }

    setMessages(prev => [...prev, userMessage])
    setInput('')
    setLoading(true)

    try {
      const res = await fetch(`${API_URL}/sessions/${sessionId}/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query })
      })

      if (!res.ok) {
        const error = await res.json()
        throw new Error(error.detail || 'Failed to send message')
      }

      const data = await res.json()

      // Check if user has switched sessions while waiting
      if (activeSessionRef.current === sessionId) {
        setMessages(prev => [...prev, data.assistant_message])
        await fetchSessions()
      }
    } catch (err) {
      if (activeSessionRef.current === sessionId) {
        setMessages(prev => [...prev, {
          role: 'error',
          content: err.message,
          timestamp: new Date().toISOString()
        }])
      }
    } finally {
      if (activeSessionRef.current === sessionId) {
        setLoading(false)
      }
    }
  }

  const handleFileUpload = async (e) => {
    const file = e.target.files[0]
    if (!file) return
    
    let sessionId = currentSessionId
    if (!sessionId) {
      try {
        const res = await fetch(`${API_URL}/sessions`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({})
        })
        const data = await res.json()
        setCurrentSessionId(data.id)
        localStorage.setItem('currentSessionId', data.id)
        activeSessionRef.current = data.id
        sessionId = data.id
        await fetchSessions()
      } catch (err) {
        console.error('Failed to create session for upload:', err)
        return
      }
    }
    
    const formData = new FormData()
    formData.append('file', file)
    
    setUploading(true)
    try {
      const res = await fetch(`${API_URL}/sessions/${sessionId}/upload`, {
        method: 'POST',
        body: formData
      })
      if (res.ok) {
        // Reload session to fetch the new system message confirming upload
        await loadSession(sessionId)
      }
    } catch (err) {
      console.error('Failed to upload file:', err)
    } finally {
      setUploading(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  const copyToClipboard = (text, id) => {
    navigator.clipboard.writeText(text).then(() => {
      setCopiedCode(id)
      setTimeout(() => setCopiedCode(null), 2000)
    })
  }

  const copyConversation = () => {
    const text = messages.map(m => `[${m.role.toUpperCase()}] ${new Date(m.timestamp).toLocaleString()}\n${m.content}\n`).join('\n')
    copyToClipboard(text, 'chat')
  }

  return (
    <div className="app">
      {/* Sidebar */}
      <aside className={`sidebar ${sidebarOpen ? 'open' : 'closed'}`}>
        <div className="sidebar-header">
          <h2>💬 Chats</h2>
          <button className="new-chat-btn" onClick={createSession}>
            + New Chat
          </button>
        </div>
        <div className="sessions-list">
          {sessions.map(session => (
            <div
              key={session.id}
              className={`session-item ${currentSessionId === session.id ? 'active' : ''}`}
              onClick={() => loadSession(session.id)}
            >
              <span className="session-name">{session.name}</span>
              <span className="session-count">{session.message_count} msgs</span>
              <button
                className="delete-btn"
                onClick={(e) => deleteSession(session.id, e)}
              >
                ×
              </button>
            </div>
          ))}
          {sessions.length === 0 && (
            <p className="no-sessions">No chats yet. Start a new one!</p>
          )}
        </div>
        <div className="sidebar-footer">
          <div className={`status-badge ${systemStatus.graph_ready ? 'ready' : 'building'}`}>
            {systemStatus.graph_ready ? '🟢 Ready' : '🔄 Building...'}
          </div>
        </div>
      </aside>

      {/* Toggle sidebar button */}
      <button
        className="sidebar-toggle"
        onClick={() => setSidebarOpen(!sidebarOpen)}
      >
        {sidebarOpen ? '◀' : '▶'}
      </button>

      {/* Main chat area */}
      <main className="chat-area">
        <header className="chat-header">
          <div className="header-left">
            <h1>🤖 Multi-Agent Chat</h1>
            <span className="model-info">LangGraph + Ollama</span>
          </div>
        </header>

        <div className="messages-container">
          {messages.length === 0 && (
            <div className="welcome-message">
              <h2>Welcome! 👋</h2>
              <p>Start a conversation with the multi-agent system.</p>
              <p>Ask questions about your documents or just say hello!</p>
            </div>
          )}
          {messages.map((msg, idx) => (
            <div key={idx} className={`message ${msg.role}`}>
              <div className="message-avatar">
                {msg.role === 'user' ? '👤' : msg.role === 'error' ? '⚠️' : '🤖'}
              </div>
              <div className="message-content">
                <button
                  className={`copy-msg-btn ${copiedCode === `msg-${idx}` ? 'copied' : ''}`}
                  onClick={() => copyToClipboard(msg.content, `msg-${idx}`)}
                  title="Copy message"
                >
                  {copiedCode === `msg-${idx}` ? '✓' : '📋'}
                </button>
                <ReactMarkdown
                  remarkPlugins={[remarkGfm]}
                  components={{
                    code({ node, inline, className, children, ...props }) {
                      const match = /language-(\w+)/.exec(className || '')
                      return !inline && match ? (
                        <div className="code-block-wrapper">
                          <div className="code-block-header">
                            <span>{match[1]}</span>
                            <button
                              className="copy-code-btn"
                              onClick={() => copyToClipboard(String(children).replace(/\n$/, ''), idx)}
                            >
                              {copiedCode === idx ? '✓ Copied' : '📋 Copy'}
                            </button>
                          </div>
                          <SyntaxHighlighter
                            style={vscDarkPlus}
                            language={match[1]}
                            PreTag="div"
                            {...props}
                          >
                            {String(children).replace(/\n$/, '')}
                          </SyntaxHighlighter>
                        </div>
                      ) : (
                        <code className={className} {...props}>
                          {children}
                        </code>
                      )
                    }
                  }}
                >
                  {msg.content}
                </ReactMarkdown>
                <span className="message-time">
                  {new Date(msg.timestamp).toLocaleTimeString()}
                </span>
              </div>
            </div>
          ))}
          {loading && (
            <div className="message assistant loading">
              <div className="message-avatar">🤖</div>
              <div className="message-content">
                <div className="typing-indicator">
                  <span></span><span></span><span></span>
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <form className="input-area" onSubmit={sendMessage}>
          <input
            type="file"
            ref={fileInputRef}
            style={{ display: 'none' }}
            onChange={handleFileUpload}
            accept="image/*,.pdf,.md,.txt"
          />
          <button 
            type="button" 
            className="upload-btn"
            style={{ background: 'none', border: 'none', fontSize: '1.5rem', cursor: 'pointer', padding: '0 10px' }}
            onClick={() => fileInputRef.current?.click()}
            disabled={uploading || loading || !systemStatus.graph_ready}
            title="Upload Document or Image"
          >
            {uploading ? '⏳' : '📎'}
          </button>
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={systemStatus.graph_ready ? "Type your message..." : "Graph is building, please wait..."}
            disabled={loading || !systemStatus.graph_ready}
          />
          <button
            type="submit"
            disabled={loading || !input.trim() || !systemStatus.graph_ready}
          >
            {loading ? '...' : '➤'}
          </button>
        </form>
      </main>
    </div>
  )
}

export default App
