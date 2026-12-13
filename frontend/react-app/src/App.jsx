
import { useEffect, useState } from 'react'
import {
  Activity, BrainCircuit, ChartNoAxesCombined, ChevronDown,
  CircleHelp, Cpu, LayoutDashboard, MessageSquare, Network,
  PanelLeftClose, Send, Settings, ShieldCheck, Sparkles,
  ThumbsDown, ThumbsUp, Zap, Menu, RefreshCw, Plus, Brain, Trash2
} from 'lucide-react'
import {
  Area, AreaChart, CartesianGrid, ResponsiveContainer,
  Tooltip, XAxis, YAxis, BarChart, Bar
} from 'recharts'
import './App.css'

const API = '/api'

const initialFeatures = [0.9, 0.1, 0.2, 0.2, 0.9, 0.3, 0.8, 0.9]

const navItems = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard, group: 'WORKSPACE' },
  { id: 'chat', label: 'AI Workspace', icon: MessageSquare, group: 'WORKSPACE' },
  { id: 'personalization', label: 'Personalization', icon: BrainCircuit, group: 'INTELLIGENCE' },
  { id: 'memory', label: 'Personal Memory', icon: Brain, group: 'INTELLIGENCE' },
  { id: 'federated', label: 'Federated Inference', icon: Network, group: 'INTELLIGENCE' },
  { id: 'monitor', label: 'System Monitor', icon: Activity, group: 'SYSTEM' },
]

const preferences = ['Balanced', 'Concise', 'Detailed', 'Step-by-step', 'Technical']

async function apiRequest(path, options = {}) {
  const response = await fetch(`${API}${path}`, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...options.headers },
  })
  const data = await response.json()
  if (!response.ok) throw new Error(data.detail || 'Request failed')
  return data
}

function MetricCard({ icon: Icon, label, value, note }) {
  return (
    <div className="metric-card">
      <div className="metric-top">
        <span>{label}</span>
        <div className="metric-icon"><Icon size={18} /></div>
      </div>
      <div className="metric-value">{value}</div>
      <div className="metric-note">{note}</div>
    </div>
  )
}

function TypewriterText({ text, animate = false }) {
  const fullText = String(text ?? '')
  const [displayedText, setDisplayedText] = useState(
    () => animate ? '' : fullText
  )

  useEffect(() => {
    if (!animate) {
      setDisplayedText(fullText)
      return
    }

    if (displayedText.length >= fullText.length) return

    const timer = window.setTimeout(() => {
      setDisplayedText(
        fullText.slice(0, Math.min(displayedText.length + 3, fullText.length))
      )
    }, 18)

    return () => window.clearTimeout(timer)
  }, [animate, displayedText, fullText])

  return (
    <>
      {displayedText}
      {animate && displayedText.length < fullText.length &&
        <span className="typing-cursor">▍</span>
      }
    </>
  )
}
function App() {
  const [page, setPage] = useState('overview')
  const [health, setHealth] = useState(null)
  const [personalization, setPersonalization] = useState(null)
  const [healthError, setHealthError] = useState('')
  const [loading, setLoading] = useState(false)
  const [preference, setPreference] = useState('Balanced')
  const [message, setMessage] = useState('')
  const [messages, setMessages] = useState([])
  const [conversationId, setConversationId] = useState(
    () => localStorage.getItem('federated_ai_conversation_id') || null
  )
  const [chatError, setChatError] = useState('')
  const [features, setFeatures] = useState(initialFeatures)
  const [prediction, setPrediction] = useState(null)
  const [predictionError, setPredictionError] = useState('')
  const [mobileOpen, setMobileOpen] = useState(false)

  // Persistent personal memory management
  const [memories, setMemories] = useState([])
  const [memoryLoading, setMemoryLoading] = useState(false)
  const [memorySaving, setMemorySaving] = useState(false)
  const [memoryError, setMemoryError] = useState('')
  const [memoryNotice, setMemoryNotice] = useState('')
  const [memoryKey, setMemoryKey] = useState('')
  const [memoryValue, setMemoryValue] = useState('')
  const [memoryCategory, setMemoryCategory] = useState('general')
  const [editingMemoryId, setEditingMemoryId] = useState(null)

  async function loadMemories() {
    setMemoryLoading(true)
    setMemoryError('')
    try {
      const result = await apiRequest('/memories')
      setMemories(result.memories || [])
    } catch (error) {
      setMemoryError(error.message)
    } finally {
      setMemoryLoading(false)
    }
  }

  function resetMemoryForm() {
    setMemoryKey('')
    setMemoryValue('')
    setMemoryCategory('general')
    setEditingMemoryId(null)
  }

  function editMemory(memory) {
    setEditingMemoryId(memory.id)
    setMemoryKey(memory.memory_key)
    setMemoryValue(memory.memory_value)
    setMemoryCategory(memory.category || 'general')
    setMemoryError('')
    setMemoryNotice('')
  }

  async function saveMemory(event) {
    event.preventDefault()
    if (!memoryKey.trim() || !memoryValue.trim() || memorySaving) return

    setMemorySaving(true)
    setMemoryError('')
    setMemoryNotice('')

    const payload = {
      memory_key: memoryKey.trim(),
      memory_value: memoryValue.trim(),
      category: memoryCategory.trim() || 'general',
    }

    try {
      if (editingMemoryId !== null) {
        await apiRequest(`/memories/${editingMemoryId}`, {
          method: 'PUT',
          body: JSON.stringify(payload),
        })
        setMemoryNotice('Memory updated successfully.')
      } else {
        await apiRequest('/memories', {
          method: 'POST',
          body: JSON.stringify(payload),
        })
        setMemoryNotice('Memory saved successfully.')
      }

      resetMemoryForm()
      await loadMemories()
    } catch (error) {
      setMemoryError(error.message)
    } finally {
      setMemorySaving(false)
    }
  }

  async function removeMemory(memory) {
    const confirmed = window.confirm(
      `Delete the memory "${memory.memory_key}"? This cannot be undone.`
    )
    if (!confirmed) return

    setMemoryError('')
    setMemoryNotice('')

    try {
      await apiRequest(`/memories/${memory.id}`, { method: 'DELETE' })
      if (editingMemoryId === memory.id) resetMemoryForm()
      setMemoryNotice('Memory deleted successfully.')
      await loadMemories()
    } catch (error) {
      setMemoryError(error.message)
    }
  }

  async function refreshData() {
    try {
      const [h, p] = await Promise.all([
        apiRequest('/health'),
        apiRequest('/personalize-from-feedback'),
      ])
      setHealth(h)
      setPersonalization(p)
      setHealthError('')
    } catch (error) {
      setHealthError(error.message)
    }
  }

  useEffect(() => {
    refreshData()
  }, [])

  useEffect(() => {
    let cancelled = false

    async function restoreConversation() {
      const savedId = localStorage.getItem('federated_ai_conversation_id')
      if (!savedId) return

      try {
        const result = await apiRequest(
          `/conversations/${encodeURIComponent(savedId)}`
        )

        if (cancelled) return

        const restored = []
        let previousQuestion = ''

        for (const item of result.messages || []) {
          if (item.role === 'user') {
            previousQuestion = item.content
            restored.push({
              role: 'user',
              content: item.content,
            })
          } else if (item.role === 'assistant') {
            restored.push({
              role: 'assistant',
              content: item.content,
              question: previousQuestion,
              preference: 'Balanced',
            })
          }
        }

        setConversationId(savedId)
        setMessages(restored)
      } catch (error) {
        if (!cancelled) {
          localStorage.removeItem('federated_ai_conversation_id')
          setConversationId(null)
          setChatError(`Previous conversation could not be restored: ${error.message}`)
        }
      }
    }

    restoreConversation()

    return () => {
      cancelled = true
    }
  }, [])

  function startNewChat() {
    if (loading) return

    setMessages([])
    setMessage('')
    setChatError('')
    setConversationId(null)
    localStorage.removeItem('federated_ai_conversation_id')
  }

  async function sendMessage(event) {
    event.preventDefault()
    if (!message.trim() || loading) return

    const question = message.trim()
    setMessage('')
    setChatError('')
    setMessages(prev => [...prev, { role: 'user', content: question }])
    setLoading(true)

    try {
      const result = await apiRequest('/chat', {
        method: 'POST',
        body: JSON.stringify({
          message: question,
          preference,
          conversation_id: conversationId,
        }),
      })

      if (result.conversation_id) {
        setConversationId(result.conversation_id)
        localStorage.setItem(
          'federated_ai_conversation_id',
          result.conversation_id
        )
      }

      setMessages(prev => [...prev, {
        role: 'assistant',
        content: result.response,
        animate: true,
        question,
        preference: result.preference || preference,
      }])
    } catch (error) {
      setChatError(error.message)
    } finally {
      setLoading(false)
    }
  }

  async function submitFeedback(item, liked) {
    try {
      await apiRequest('/feedback', {
        method: 'POST',
        body: JSON.stringify({
          message: item.question,
          response: item.content,
          preference: item.preference,
          liked: liked ? 1 : 0,
        }),
      })
      refreshData()
    } catch (error) {
      setChatError(`Feedback failed: ${error.message}`)
    }
  }

  async function runPrediction() {
    setLoading(true)
    setPredictionError('')
    setPrediction(null)
    try {
      const result = await apiRequest('/federated-predict', {
        method: 'POST',
        body: JSON.stringify({ features }),
      })
      setPrediction(result)
    } catch (error) {
      setPredictionError(error.message)
    } finally {
      setLoading(false)
    }
  }

  const scoreData = personalization?.scores
    ? Object.entries(personalization.scores).map(([name, score]) => ({
        name, score: Number((score * 100).toFixed(1)),
      }))
    : []

  const backendServices = health ? [
    ['AI model', health.ai_model],
    ['Personalization engine', health.personalization],
    ['Ollama configuration', health.ollama],
    ['Federated model', health.federated_model],
  ] : []

  function navigate(id) {
    setPage(id)
    setMobileOpen(false)
    if (id === 'memory') loadMemories()
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileOpen ? 'mobile-open' : ''}`}>
        <div className="brand">
          <div className="brand-symbol"><BrainCircuit size={24} /></div>
          <div>
            <div className="brand-name">Federated<span>AI</span></div>
            <div className="brand-subtitle">INTELLIGENCE STUDIO</div>
          </div>
        </div>

        <div className="workspace-switch">
          <div className="workspace-avatar">F</div>
          <div className="workspace-info">
            <strong>Personal Workspace</strong>
            <span>Research environment</span>
          </div>
          <ChevronDown size={15} />
        </div>

        {['WORKSPACE', 'INTELLIGENCE', 'SYSTEM'].map(group => (
          <div className="nav-group" key={group}>
            <div className="nav-heading">{group}</div>
            {navItems.filter(item => item.group === group).map(item => {
              const Icon = item.icon
              return (
                <button
                  key={item.id}
                  className={`nav-item ${page === item.id ? 'active' : ''}`}
                  onClick={() => navigate(item.id)}
                >
                  <Icon size={18} />
                  <span>{item.label}</span>
                  {page === item.id && <span className="active-dot" />}
                </button>
              )
            })}
          </div>
        ))}

        <div className="sidebar-bottom">
          <div className="sidebar-status">
            <div className="status-pulse" />
            <div><strong>Local environment</strong><span>Backend connection</span></div>
          </div>
          <button className="nav-item" onClick={() => navigate('monitor')}>
            <Settings size={18} /><span>System settings</span>
          </button>
          <div className="user-profile">
            <div className="user-avatar">U</div>
            <div><strong>Project Developer</strong><span>Administrator</span></div>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button className="icon-button mobile-menu" onClick={() => setMobileOpen(!mobileOpen)}><Menu size={19} /></button>
            <div className="breadcrumb">Studio <span>/</span> <strong>{navItems.find(n => n.id === page)?.label || 'Overview'}</strong></div>
          </div>
          <div className="topbar-right">
            <div className={`connection-pill ${health ? 'connected' : 'disconnected'}`}>
              <span /> {health ? 'Backend connected' : 'Connection pending'}
            </div>
            <button className="icon-button" title="Refresh data" onClick={refreshData}><RefreshCw size={17} /></button>
            <div className="top-avatar">U</div>
          </div>
        </header>

        <div className="content">
          {page === 'overview' && (
            <>
              <section className="welcome-section">
                <div>
                  <div className="eyebrow"><Sparkles size={14} /> INTELLIGENCE OVERVIEW</div>
                  <h1>Your AI workspace,<br /><span>working smarter.</span></h1>
                  <p>Monitor your personalized assistant and federated intelligence from one place.</p>
                </div>
                <div className="welcome-art"><div className="orbit orbit-one" /><div className="orbit orbit-two" /><div className="orbit-core"><BrainCircuit size={43} /></div><div className="orbit-node node-one"><Cpu size={17} /></div><div className="orbit-node node-two"><Network size={17} /></div></div>
              </section>

              {healthError && <div className="error-banner">Backend connection: {healthError}</div>}

              <div className="section-heading"><div><h2>System at a glance</h2><p>Current backend-reported information</p></div><span className="live-label"><span /> LIVE STATUS</span></div>
              <div className="metrics-grid">
                <MetricCard icon={ShieldCheck} label="Backend status" value={health?.status || 'Checking'} note="FastAPI service" />
                <MetricCard icon={BrainCircuit} label="AI model" value={health?.ai_model || '—'} note="Intent classification" />
                <MetricCard icon={Network} label="Federated model" value={health?.federated_model || '—'} note="Inference availability" />
                <MetricCard icon={Sparkles} label="Feedback records" value={personalization?.feedback_count ?? '—'} note="Personalization data" />
              </div>

              <div className="dashboard-grid">
                <div className="panel activity-panel">
                  <div className="panel-heading"><div><h3>Personalization intelligence</h3><p>Preference recommendation from feedback</p></div><BrainCircuit size={20} /></div>
                  {personalization?.recommended_preference ? (
                    <div className="recommendation">
                      <div className="recommendation-icon"><Sparkles size={21} /></div>
                      <div><span>RECOMMENDED PREFERENCE</span><h2>{personalization.recommended_preference}</h2><p>Based on {personalization.feedback_count} feedback records</p></div>
                    </div>
                  ) : <div className="empty-state">More feedback is needed to generate a preference recommendation.</div>}
                  <button className="text-action" onClick={() => navigate('personalization')}>Explore personalization <span>→</span></button>
                </div>

                <div className="panel quick-panel">
                  <div className="panel-heading"><div><h3>Quick actions</h3><p>Jump into your workspace</p></div><Zap size={20} /></div>
                  <button className="quick-action" onClick={() => navigate('chat')}><div className="quick-icon purple"><MessageSquare size={18} /></div><div><strong>Start a conversation</strong><span>Chat with your AI assistant</span></div><span className="quick-arrow">→</span></button>
                  <button className="quick-action" onClick={() => navigate('federated')}><div className="quick-icon blue"><Network size={18} /></div><div><strong>Run inference</strong><span>Test your federated model</span></div><span className="quick-arrow">→</span></button>
                </div>
              </div>
            </>
          )}

          {page === 'chat' && (
            <section className="page-section">
              <div className="page-intro"><div className="eyebrow"><Sparkles size={14} /> AI WORKSPACE</div><h1>Think with your <span>AI assistant.</span></h1><p>Ask questions and help shape your assistant through feedback.</p></div>
              <div className="chat-layout">
                <div className="chat-panel">
                  <div className="chat-header">
                    <div className="assistant-avatar"><BrainCircuit size={21} /></div>
                    <div>
                      <strong>Federated AI Assistant</strong>
                      <span><span className="status-pulse" /> Conversation memory enabled</span>
                    </div>
                    <button
                      type="button"
                      className="new-chat-button"
                      onClick={startNewChat}
                      disabled={loading}
                      title="Start a separate conversation"
                    >
                      <Plus size={14} /> New Chat
                    </button>
                    <div className="chat-model">QWEN LOCAL</div>
                  </div>
                  <div className="chat-messages">
                    {messages.length === 0 && <div className="chat-empty"><div className="empty-brain"><BrainCircuit size={38} /></div><h2>What would you like to explore?</h2><p>Your assistant is ready. Start a conversation to see personalized responses.</p><div className="suggestions"><button onClick={() => setMessage('Explain federated meta-learning in simple terms.')}>Explain federated meta-learning</button><button onClick={() => setMessage('How does personalization work?')}>How does personalization work?</button><button onClick={() => setMessage('What is the role of edge devices?')}>Explore edge devices</button></div></div>}
                    {messages.map((item, index) => (
                      <div className={`message-row ${item.role}`} key={index}>
                        <div className="message-avatar">{item.role === 'assistant' ? <BrainCircuit size={17} /> : 'U'}</div>
                        <div className="message-content"><span className="message-author">{item.role === 'assistant' ? 'AI ASSISTANT' : 'YOU'}</span><div className="message-bubble"><TypewriterText text={item.content} animate={item.animate} /></div>
                          {item.role === 'assistant' && item.question && <div className="feedback-actions"><span>Was this helpful?</span><button title="Helpful" onClick={() => submitFeedback(item, true)}><ThumbsUp size={15} /></button><button title="Not helpful" onClick={() => submitFeedback(item, false)}><ThumbsDown size={15} /></button></div>}
                        </div>
                      </div>
                    ))}
                    {loading && <div className="typing-indicator"><span /><span /><span /> Assistant is thinking</div>}
                  </div>
                  {chatError && <div className="inline-error">{chatError}</div>}
                  <form className="chat-composer" onSubmit={sendMessage}>
                    <input value={message} onChange={e => setMessage(e.target.value)} placeholder="Message your assistant..." />
                    <button type="submit" disabled={loading || !message.trim()}><Send size={17} /></button>
                  </form>
                  <div className="chat-footer"><span>Responses are processed through your local backend.</span><div className="preference-select"><span>Style:</span><select value={preference} onChange={e => setPreference(e.target.value)}>{preferences.map(p => <option key={p}>{p}</option>)}</select></div></div>
                </div>
                <div className="chat-side panel"><div className="panel-heading"><div><h3>Assistant profile</h3><p>Current configuration</p></div><BrainCircuit size={19} /></div><div className="profile-block"><div className="profile-illustration"><BrainCircuit size={35} /></div><h3>Personalized AI</h3><span>Federated intelligence</span></div><div className="profile-detail"><span>RESPONSE STYLE</span><strong>{preference}</strong></div><div className="profile-detail"><span>BACKEND</span><strong>{health?.status || 'Checking'}</strong></div><div className="profile-detail"><span>FEEDBACK COUNT</span><strong>{personalization?.feedback_count ?? '—'}</strong></div></div>
              </div>
            </section>
          )}

          {page === 'personalization' && (
            <section className="page-section">
              <div className="page-intro"><div className="eyebrow"><BrainCircuit size={14} /> ADAPTIVE INTELLIGENCE</div><h1>Built around <span>your preferences.</span></h1><p>Explore the preference scores generated by your feedback data.</p></div>
              <div className="metrics-grid two-metrics"><MetricCard icon={MessageSquare} label="Feedback records" value={personalization?.feedback_count ?? '—'} note="Collected user feedback" /><MetricCard icon={Sparkles} label="Recommended style" value={personalization?.recommended_preference || 'Not available'} note="Current model recommendation" /></div>
              <div className="panel chart-panel"><div className="panel-heading"><div><h3>Preference score analysis</h3><p>Model scores returned by your backend, displayed as percentages</p></div><ChartNoAxesCombined size={21} /></div>
                {scoreData.length ? <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><BarChart data={scoreData} margin={{ top: 15, right: 15, left: 0, bottom: 10 }}><CartesianGrid strokeDasharray="3 3" stroke="#263149" vertical={false} /><XAxis dataKey="name" stroke="#8290aa" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis stroke="#8290aa" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} domain={[0, 100]} /><Tooltip contentStyle={{ background: '#151e31', border: '1px solid #303c55', borderRadius: 10 }} /><Bar dataKey="score" name="Preference score" fill="#8b7bff" radius={[6, 6, 0, 0]} /></BarChart></ResponsiveContainer></div> : <div className="empty-state">Preference scores are not available yet.</div>}
              </div>
              <div className="panel score-list"><div className="panel-heading"><div><h3>Preference breakdown</h3><p>Exact score values from the personalization endpoint</p></div></div>{scoreData.map(item => <div className="score-row" key={item.name}><div><strong>{item.name}</strong><span>{item.score.toFixed(1)}%</span></div><div className="score-track"><div style={{ width: `${Math.min(100, item.score)}%` }} /></div></div>)}</div>
            </section>
          )}

          {page === 'memory' && (
            <section className="page-section">
              <div className="page-intro">
                <div className="eyebrow"><Brain size={14} /> LONG-TERM CONTEXT</div>
                <h1>Your assistant, <span>remembers.</span></h1>
                <p>Manage information your AI assistant can use across separate conversations. Memories are stored locally in your project database.</p>
              </div>

              <div className="metrics-grid two-metrics">
                <MetricCard
                  icon={Brain}
                  label="Saved memories"
                  value={memories.length}
                  note="Persistent personal memory records"
                />
                <MetricCard
                  icon={ShieldCheck}
                  label="Storage"
                  value="Local"
                  note="Stored in your SQLite database"
                />
              </div>

              <div className="memory-layout">
                <form className="panel memory-form" onSubmit={saveMemory}>
                  <div className="panel-heading">
                    <div>
                      <h3>{editingMemoryId !== null ? 'Edit memory' : 'Add a memory'}</h3>
                      <p>Choose what the assistant should remember.</p>
                    </div>
                    <Brain size={20} />
                  </div>

                  <label className="memory-label" htmlFor="memory-key">Memory key</label>
                  <input
                    id="memory-key"
                    className="memory-input"
                    value={memoryKey}
                    onChange={event => setMemoryKey(event.target.value)}
                    placeholder="e.g. project_name"
                    maxLength={200}
                    required
                    disabled={editingMemoryId !== null}
                  />
                  {editingMemoryId !== null && (
                    <p className="memory-hint">The key stays fixed while editing to protect existing records.</p>
                  )}

                  <label className="memory-label" htmlFor="memory-value">What should be remembered?</label>
                  <textarea
                    id="memory-value"
                    className="memory-textarea"
                    value={memoryValue}
                    onChange={event => setMemoryValue(event.target.value)}
                    placeholder="Write the information your assistant should remember..."
                    maxLength={2000}
                    rows={5}
                    required
                  />

                  <label className="memory-label" htmlFor="memory-category">Category</label>
                  <select
                    id="memory-category"
                    className="memory-input"
                    value={memoryCategory}
                    onChange={event => setMemoryCategory(event.target.value)}
                  >
                    <option value="general">General</option>
                    <option value="preferences">Preferences</option>
                    <option value="project">Project</option>
                    <option value="work">Work</option>
                    <option value="learning">Learning</option>
                  </select>

                  {memoryError && <div className="inline-error">{memoryError}</div>}
                  {memoryNotice && <div className="memory-notice">{memoryNotice}</div>}

                  <div className="feature-buttons">
                    {editingMemoryId !== null && (
                      <button type="button" className="secondary-button" onClick={resetMemoryForm}>
                        Cancel
                      </button>
                    )}
                    <button type="submit" className="primary-button" disabled={memorySaving}>
                      <Plus size={15} />
                      {memorySaving ? 'Saving...' : editingMemoryId !== null ? 'Update memory' : 'Save memory'}
                    </button>
                  </div>
                </form>

                <div className="panel memory-list-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Saved memories</h3>
                      <p>Information available to the assistant across chats.</p>
                    </div>
                    <button type="button" className="secondary-button" onClick={loadMemories} disabled={memoryLoading}>
                      <RefreshCw size={14} />
                      {memoryLoading ? 'Loading...' : 'Refresh'}
                    </button>
                  </div>

                  {memoryLoading ? (
                    <div className="empty-state">Loading your memories...</div>
                  ) : memories.length === 0 ? (
                    <div className="empty-state">
                      <Brain size={30} />
                      <h3>No memories saved yet</h3>
                      <p>Add information using the form to give your assistant persistent context.</p>
                    </div>
                  ) : (
                    <div className="memory-list">
                      {memories.map(memory => (
                        <article className="memory-card" key={memory.id}>
                          <div className="memory-card-top">
                            <div>
                              <strong>{memory.memory_key}</strong>
                              <span className="memory-category">{memory.category || 'general'}</span>
                            </div>
                            <div className="memory-actions">
                              <button type="button" className="secondary-button" onClick={() => editMemory(memory)}>
                                Edit
                              </button>
                              <button type="button" className="memory-delete-button" title="Delete memory" onClick={() => removeMemory(memory)}>
                                <Trash2 size={15} />
                              </button>
                            </div>
                          </div>
                          <p>{memory.memory_value}</p>
                          <span className="memory-date">Updated: {memory.updated_at || memory.created_at || 'Date unavailable'}</span>
                        </article>
                      ))}
                    </div>
                  )}
                </div>
              </div>
              <div className="monitor-note">
                <ShieldCheck size={17} />
                <p>Only saved memory records are used as long-term context. Deleting a memory removes it from future memory retrieval; it does not delete old conversation history.</p>
              </div>
            </section>
          )}

          {page === 'federated' && (
            <section className="page-section">
              <div className="page-intro"><div className="eyebrow"><Network size={14} /> FEDERATED INTELLIGENCE</div><h1>Model <span>inference lab.</span></h1><p>Adjust the eight input features and run inference using your federated model.</p></div>
              <div className="inference-layout">
                <div className="panel feature-panel"><div className="panel-heading"><div><h3>Input configuration</h3><p>Eight numerical features · Range 0.00–1.00</p></div><SlidersIcon /></div>
                  {features.map((value, index) => <div className="feature-slider" key={index}><div><label>Feature {index + 1}</label><strong>{value.toFixed(2)}</strong></div><input type="range" min="0" max="1" step="0.01" value={value} onChange={e => setFeatures(prev => prev.map((v, i) => i === index ? Number(e.target.value) : v))} /></div>)}
                  <div className="feature-buttons"><button className="secondary-button" onClick={() => { setFeatures(initialFeatures); setPrediction(null) }}>Reset values</button><button className="primary-button" onClick={runPrediction} disabled={loading}><Zap size={16} /> {loading ? 'Running...' : 'Run inference'}</button></div>
                  {predictionError && <div className="inline-error">{predictionError}</div>}
                </div>
                <div className="panel result-panel"><div className="panel-heading"><div><h3>Inference result</h3><p>Output from the backend model</p></div><Cpu size={20} /></div>
                  {prediction ? <><div className="prediction-result"><span>PREDICTED CLASS</span><div>{String(prediction.prediction)}</div><p>Federated model output</p></div><div className="probability-list"><h4>Class probabilities</h4>{(prediction.probabilities || []).map((prob, i) => <div className="probability-row" key={i}><div><span>Class {i}</span><strong>{(Number(prob) * 100).toFixed(2)}%</strong></div><div className="score-track"><div style={{ width: `${Number(prob) * 100}%` }} /></div></div>)}</div><div className="model-label">MODEL · {prediction.model || 'Federated model'}</div></> : <div className="result-empty"><div><Network size={35} /></div><h3>Awaiting inference</h3><p>Configure your input features and run the model to see the prediction.</p></div>}
                </div>
              </div>
            </section>
          )}

          {page === 'monitor' && (
            <section className="page-section">
              <div className="page-intro"><div className="eyebrow"><Activity size={14} /> SYSTEM OBSERVABILITY</div><h1>Your system, <span>in focus.</span></h1><p>Backend-reported service status and component availability.</p></div>
              {healthError && <div className="error-banner">{healthError}</div>}
              <div className="panel monitor-panel"><div className="panel-heading"><div><h3>Backend component status</h3><p>Information returned by GET /health</p></div><button className="secondary-button" onClick={refreshData}><RefreshCw size={15} /> Refresh</button></div>
                {backendServices.map(([name, status]) => <div className="service-row" key={name}><div className="service-icon"><Cpu size={18} /></div><div className="service-info"><strong>{name}</strong><span>Backend-reported status</span></div><span className={`service-status ${status === 'loaded' || status === 'configured' ? 'ok' : 'unknown'}`}><span />{status || 'Unknown'}</span></div>)}
                {!health && <div className="empty-state">Waiting for backend health information.</div>}
              </div>
              <div className="monitor-note"><CircleHelp size={17} /><p>These statuses are reported by the backend health endpoint. They do not independently verify the availability of every external dependency.</p></div>
            </section>
          )}

          <footer className="footer"><span>FEDERATED AI STUDIO</span><span>Personalized intelligence · Edge computing</span></footer>
        </div>
      </main>
    </div>
  )
}

function SlidersIcon() {
  return <Activity size={20} />
}

export default App
