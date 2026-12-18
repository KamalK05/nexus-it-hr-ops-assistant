import { useEffect, useMemo, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  Activity,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  FileText,
  GitBranch,
  Loader2,
  Play,
  RefreshCw,
  ScrollText,
  Search,
  Send,
  ShieldCheck,
  Ticket as TicketIcon,
  Upload,
  Wrench,
  X,
  XCircle,
} from 'lucide-react'
import {
  checkHealth,
  fetchDailyLogs,
  fetchKbDoc,
  fetchTickets,
  getDocumentDownloadUrl,
  normalizeKbPath,
  sendChatMessage,
  streamNdjson,
  type EvidenceArticle,
  type FlowStep,
  type HealthResponse,
  type Ticket,
  type TokenSummary,
  type ToolEvent,
} from './lib/api'
import ObservabilityDashboard, {
  type ParsedLog,
  type SessionTurnMetric,
} from './components/ObservabilityDashboard'

type Tab = 'chat' | 'tickets' | 'polisher' | 'logs'

interface ChatMsg {
  role: 'user' | 'assistant'
  content: string
  intent?: string | null
  toolsUsed?: string[]
  tokenUsage?: TokenSummary
  evidence?: EvidenceArticle[]
  toolEvents?: ToolEvent[]
  flowSteps?: FlowStep[]
}

const PROMPT_COST_PER_M = 0.15
const COMPLETION_COST_PER_M = 0.6

function createThreadId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `web-${crypto.randomUUID().slice(0, 8)}`
  }
  const fallback =
    Date.now().toString(36).slice(-4) + Math.random().toString(36).slice(2, 6)
  return `web-${fallback}`
}

export default function App() {
  const [tab, setTab] = useState<Tab>('chat')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const [messages, setMessages] = useState<ChatMsg[]>([
    {
      role: 'assistant',
      content: 'Hi! Ask me about IT/HR policies, employee details, or create a support ticket.',
    },
  ])
  const [sessionMetrics, setSessionMetrics] = useState<SessionTurnMetric[]>([])
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const [tickets, setTickets] = useState<Ticket[]>([])
  const [expandedTrace, setExpandedTrace] = useState<Record<number, boolean>>({})
  const [activeDoc, setActiveDoc] = useState<{ title: string; anchor?: string; content: string } | null>(null)
  const [threadId] = useState(() => createThreadId())

  const chatEndRef = useRef<HTMLDivElement | null>(null)

  const [rawLogs, setRawLogs] = useState('')
  const [logSearch, setLogSearch] = useState('')
  const [logLevel, setLogLevel] = useState('ALL')

  const [docFile, setDocFile] = useState<File | null>(null)
  const [docTone, setDocTone] = useState('formal_corporate')
  const [docJobId, setDocJobId] = useState<string | null>(null)
  const [docStatus, setDocStatus] = useState<'idle' | 'planning' | 'awaiting_approval' | 'executing' | 'completed' | 'cancelled' | 'error'>('idle')
  const [docEvents, setDocEvents] = useState<string[]>([])
  const [docPlan, setDocPlan] = useState<string[]>([])
  const [docResult, setDocResult] = useState<Record<string, unknown> | null>(null)
  const [docError, setDocError] = useState<string | null>(null)

  useEffect(() => {
    checkHealth()
      .then((res) => {
        setHealth(res)
        setApiOnline(true)
      })
      .catch(() => setApiOnline(false))
  }, [])

  useEffect(() => {
    if (tab === 'chat') {
      chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
    }
  }, [messages, sending, tab])

  useEffect(() => {
    if (tab === 'tickets') {
      fetchTickets().then(setTickets).catch(() => setTickets([]))
    } else if (tab === 'logs') {
      loadLogs()
    }
  }, [tab])

  function loadLogs() {
    fetchDailyLogs()
      .then(setRawLogs)
      .catch(() => setRawLogs(''))
  }

  const parsedLogs = useMemo<ParsedLog[]>(() => {
    if (!rawLogs.trim()) return []
    return rawLogs
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean)
      .map((line) => {
        try {
          return JSON.parse(line) as ParsedLog
        } catch {
          return { message: line, level: 'RAW', timestamp: '' }
        }
      })
      .reverse()
  }, [rawLogs])

  const filteredLogs = useMemo(() => {
    const q = logSearch.trim().toLowerCase()
    return parsedLogs.filter((entry) => {
      if (logLevel !== 'ALL' && (entry.level || '').toUpperCase() !== logLevel) return false
      if (!q) return true
      return JSON.stringify(entry).toLowerCase().includes(q)
    })
  }, [parsedLogs, logLevel, logSearch])

  async function openKbDoc(hrefOrPath: string) {
    let docParam = hrefOrPath
    if (hrefOrPath.includes('kb_doc=')) {
      const queryPart = hrefOrPath.split('?')[1] || ''
      const params = new URLSearchParams(queryPart)
      docParam = params.get('kb_doc') || hrefOrPath
    }
    const { file, anchor } = normalizeKbPath(docParam)
    try {
      const doc = await fetchKbDoc(file)
      setActiveDoc({
        title: doc.filename || doc.relative_path || file,
        anchor,
        content: doc.content || 'Empty document.',
      })
    } catch (err) {
      setActiveDoc({
        title: file,
        anchor,
        content: `Could not load document: ${err instanceof Error ? err.message : 'Error'}`,
      })
    }
  }

  async function handleSend(e: React.FormEvent) {
    e.preventDefault()
    const text = input.trim()
    if (!text || sending) return
    setMessages((prev) => [...prev, { role: 'user', content: text }])
    setInput('')
    setSending(true)
    try {
      const res = await sendChatMessage(threadId, text)
      const usage = res.token_usage || res.token_info
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: res.reply,
          intent: res.last_intent,
          toolsUsed: res.tools_used,
          tokenUsage: usage,
          evidence: res.evidence,
          toolEvents: res.new_tool_events,
          flowSteps: res.flow_steps,
        },
      ])
      if (usage) {
        const costUsd =
          (usage.prompt_tokens / 1_000_000) * PROMPT_COST_PER_M +
          (usage.completion_tokens / 1_000_000) * COMPLETION_COST_PER_M
        setSessionMetrics((prev) => [
          ...prev,
          {
            turn: `T${prev.length + 1}`,
            promptTokens: usage.prompt_tokens,
            completionTokens: usage.completion_tokens,
            totalTokens: usage.total_tokens,
            costUsd,
            tools: res.tools_used || [],
            intent: res.last_intent,
          },
        ])
      }
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `Error: ${err instanceof Error ? err.message : 'Request failed'}`,
        },
      ])
    } finally {
      setSending(false)
    }
  }

  async function handleStartPlan() {
    if (!docFile) return
    setDocStatus('planning')
    setDocError(null)
    setDocResult(null)
    setDocPlan([])
    setDocEvents(['Uploading document & generating edit plan...'])
    setDocJobId(null)

    const formData = new FormData()
    formData.append('file', docFile)
    formData.append('tone_target', docTone)

    try {
      await streamNdjson('/api/v1/documents/plan/stream', formData, (ev) => {
        const type = String(ev.event || '')
        if (type === 'job_created' && ev.job && typeof ev.job === 'object') {
          const jid = String((ev.job as Record<string, unknown>).job_id || '')
          setDocJobId(jid)
          setDocEvents((prev) => [...prev, `Job created: ${jid}`])
        } else if (type === 'plan_ready' || Array.isArray(ev.edit_plan)) {
          const plan = (ev.edit_plan as string[]) || []
          setDocPlan(plan)
          setDocEvents((prev) => [...prev, 'Plan ready — awaiting human approval'])
          setDocStatus('awaiting_approval')
        } else if (type === 'error') {
          setDocError(String(ev.error || 'Planning failed'))
          setDocStatus('error')
        } else if (ev.node || ev.message || type) {
          setDocEvents((prev) => [...prev, `${ev.node || type}: ${ev.message || 'Done'}`])
        }
      })
      setDocStatus((curr) => (curr === 'planning' ? 'awaiting_approval' : curr))
    } catch (err) {
      setDocError(err instanceof Error ? err.message : 'Failed to start planning')
      setDocStatus('error')
    }
  }

  async function handleExecuteDecision(approved: boolean) {
    if (!docJobId) return
    setDocStatus('executing')
    setDocError(null)
    setDocEvents((prev) => [
      ...prev,
      approved ? 'Plan approved — running Execute → Review → Judge → Grounding...' : 'Rejecting plan...',
    ])

    try {
      await streamNdjson(
        `/api/v1/documents/${encodeURIComponent(docJobId)}/execute/stream`,
        JSON.stringify({ approved, edit_plan: docPlan }),
        (ev) => {
          const type = String(ev.event || '')
          if (type === 'completed') {
            setDocResult((ev.details as Record<string, unknown>) || {})
            setDocEvents((prev) => [...prev, 'Completed! Ready to download.'])
            setDocStatus('completed')
          } else if (type === 'cancelled') {
            setDocEvents((prev) => [...prev, 'Job cancelled by reviewer.'])
            setDocStatus('cancelled')
          } else if (type === 'error') {
            setDocError(String(ev.error || 'Execution failed'))
            setDocStatus('error')
          } else if (ev.node || ev.message || type) {
            setDocEvents((prev) => [...prev, `${ev.node || type}: ${ev.message || 'Updated'}`])
          }
        },
        { 'Content-Type': 'application/json' },
      )
    } catch (err) {
      setDocError(err instanceof Error ? err.message : 'Failed to execute plan')
      setDocStatus('error')
    }
  }

  function levelBadge(level?: string) {
    const l = (level || 'INFO').toUpperCase()
    if (l === 'ERROR' || l === 'CRITICAL') return 'bg-rose-100 text-rose-700 border-rose-200'
    if (l === 'WARNING' || l === 'WARN') return 'bg-amber-100 text-amber-800 border-amber-200'
    return 'bg-emerald-50 text-emerald-700 border-emerald-200'
  }

  return (
    <div className="h-screen flex bg-slate-50 overflow-hidden">
      {/* Sidebar */}
      <aside className="w-64 bg-slate-900 text-slate-100 flex flex-col p-4 shrink-0">
        <div className="flex items-center gap-2.5 px-2 py-3 mb-4">
          <div className="h-8 w-8 rounded-lg bg-indigo-500 flex items-center justify-center font-bold">
            N
          </div>
          <div>
            <h1 className="font-semibold text-sm leading-tight">NexusOps</h1>
            <p className="text-xs text-slate-400">AI IT &amp; HR Ops</p>
          </div>
        </div>

        <nav className="space-y-1 flex-1">
          <button
            onClick={() => setTab('chat')}
            className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm transition ${
              tab === 'chat' ? 'bg-indigo-600 text-white' : 'text-slate-300 hover:bg-slate-800'
            }`}
          >
            <Bot className="h-4 w-4" /> Ops Assistant
          </button>
          <button
            onClick={() => setTab('tickets')}
            className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm transition ${
              tab === 'tickets' ? 'bg-indigo-600 text-white' : 'text-slate-300 hover:bg-slate-800'
            }`}
          >
            <TicketIcon className="h-4 w-4" /> Tickets Dashboard
          </button>
          <button
            onClick={() => setTab('polisher')}
            className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm transition ${
              tab === 'polisher' ? 'bg-indigo-600 text-white' : 'text-slate-300 hover:bg-slate-800'
            }`}
          >
            <FileText className="h-4 w-4" /> Document Polisher
          </button>
          <button
            onClick={() => setTab('logs')}
            className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm transition ${
              tab === 'logs' ? 'bg-indigo-600 text-white' : 'text-slate-300 hover:bg-slate-800'
            }`}
          >
            <ScrollText className="h-4 w-4" /> Observability
          </button>
        </nav>

        <div className="border-t border-slate-800 pt-3 px-2 space-y-1.5 text-xs">
          <div className="flex items-center gap-2">
            <Activity className={`h-3.5 w-3.5 ${apiOnline ? 'text-emerald-400' : 'text-rose-400'}`} />
            <span className="text-slate-300">
              API: {apiOnline === null ? 'Checking...' : apiOnline ? 'Connected' : 'Offline'}
            </span>
          </div>
          {health && (
            <div className="text-[11px] text-slate-400 pl-5 space-y-0.5">
              <div>
                Jira:{' '}
                {health.jira_enabled
                  ? health.jira_configured
                    ? 'Connected'
                    : 'Unconfigured'
                  : 'Disabled'}
              </div>
              <div>Batch Worker: {health.embedded_batch_worker ? 'Running' : 'Off'}</div>
            </div>
          )}
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col min-w-0 h-screen overflow-hidden">
        {tab === 'chat' && (
          <div className="flex-1 flex flex-col h-full min-h-0">
            <header className="px-6 py-4 bg-white border-b border-slate-200 flex items-center justify-between shrink-0">
              <h2 className="font-semibold text-slate-800">Ops Assistant</h2>
              <span className="text-xs text-slate-500 font-mono">Thread: {threadId}</span>
            </header>

            <div className="flex-1 overflow-y-auto p-6 space-y-4">
              {messages.map((m, i) => {
                const hasTelemetry =
                  m.role === 'assistant' &&
                  Boolean(
                    m.intent ||
                      (m.toolsUsed && m.toolsUsed.length > 0) ||
                      (m.tokenUsage && m.tokenUsage.total_tokens > 0) ||
                      (m.flowSteps && m.flowSteps.length > 0),
                  )
                const isExpanded = Boolean(expandedTrace[i])

                return (
                  <div
                    key={i}
                    className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}
                  >
                    <div
                      className={`max-w-3xl rounded-2xl px-4 py-3 text-sm shadow-sm ${
                        m.role === 'user'
                          ? 'bg-indigo-600 text-white whitespace-pre-wrap'
                          : 'bg-white border border-slate-200 text-slate-800'
                      }`}
                    >
                      {m.role === 'user' ? (
                        m.content
                      ) : (
                        <>
                          <div className="space-y-2 leading-relaxed">
                            <ReactMarkdown
                              remarkPlugins={[remarkGfm]}
                              components={{
                                a: ({ href, children }) => {
                                  const url = href || ''
                                  if (url.includes('kb_doc=')) {
                                    return (
                                      <button
                                        type="button"
                                        onClick={() => openKbDoc(url)}
                                        className="inline-flex items-center text-indigo-600 hover:text-indigo-800 underline underline-offset-2 font-medium"
                                      >
                                        {children}
                                      </button>
                                    )
                                  }
                                  return (
                                    <a
                                      href={url}
                                      target="_blank"
                                      rel="noreferrer"
                                      className="text-indigo-600 hover:text-indigo-800 underline"
                                    >
                                      {children}
                                    </a>
                                  )
                                },
                                strong: ({ children }) => (
                                  <strong className="font-semibold text-slate-900">{children}</strong>
                                ),
                                ul: ({ children }) => (
                                  <ul className="list-disc pl-5 space-y-1">{children}</ul>
                                ),
                                ol: ({ children }) => (
                                  <ol className="list-decimal pl-5 space-y-1">{children}</ol>
                                ),
                                code: ({ children }) => (
                                  <code className="px-1 py-0.5 rounded bg-slate-100 text-slate-800 font-mono text-xs">
                                    {children}
                                  </code>
                                ),
                              }}
                            >
                              {m.content}
                            </ReactMarkdown>
                          </div>

                          {m.evidence && m.evidence.length > 0 && (
                            <div className="mt-3 pt-2 border-t border-slate-100 flex flex-wrap gap-1.5">
                              {m.evidence.map((art, idx) => {
                                const raw = art.local_path || art.filename || ''
                                const { file, anchor } = normalizeKbPath(raw)
                                const label = anchor ? `${file} #${anchor}` : art.title || file
                                return (
                                  <button
                                    key={idx}
                                    type="button"
                                    onClick={() => raw && openKbDoc(raw)}
                                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-blue-50 hover:bg-blue-100 text-blue-700 text-[11px] font-medium transition max-w-full truncate"
                                    title={`Open ${file}`}
                                  >
                                    <FileText className="h-3 w-3 shrink-0" />
                                    <span className="truncate">{label}</span>
                                  </button>
                                )
                              })}
                            </div>
                          )}

                          {hasTelemetry && (
                            <div className="mt-3 pt-2 border-t border-slate-100 space-y-2">
                              <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-slate-600">
                                {m.intent && (
                                  <span className="px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-700 font-medium">
                                    Intent: {m.intent}
                                  </span>
                                )}
                                {m.toolsUsed && m.toolsUsed.length > 0 && (
                                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-slate-100 text-slate-700">
                                    <Wrench className="h-3 w-3" /> {m.toolsUsed.join(', ')}
                                  </span>
                                )}
                                {m.tokenUsage && m.tokenUsage.total_tokens > 0 && (
                                  <span
                                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-amber-50 text-amber-800 font-mono"
                                    title={`Prompt: ${m.tokenUsage.prompt_tokens} | Completion: ${m.tokenUsage.completion_tokens}`}
                                  >
                                    <Cpu className="h-3 w-3" />
                                    {m.tokenUsage.total_tokens} tok ({m.tokenUsage.prompt_tokens}↑ /{' '}
                                    {m.tokenUsage.completion_tokens}↓)
                                  </span>
                                )}
                                {((m.flowSteps && m.flowSteps.length > 0) ||
                                  (m.toolEvents && m.toolEvents.length > 0)) && (
                                  <button
                                    type="button"
                                    onClick={() =>
                                      setExpandedTrace((prev) => ({ ...prev, [i]: !prev[i] }))
                                    }
                                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-50 hover:bg-emerald-100 text-emerald-700 font-medium transition ml-auto"
                                  >
                                    <GitBranch className="h-3 w-3" />
                                    Process Trace
                                    {isExpanded ? (
                                      <ChevronUp className="h-3 w-3" />
                                    ) : (
                                      <ChevronDown className="h-3 w-3" />
                                    )}
                                  </button>
                                )}
                              </div>

                              {isExpanded && (
                                <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5 text-[11px] font-mono text-slate-700 space-y-2 max-h-60 overflow-y-auto">
                                  {m.flowSteps && m.flowSteps.length > 0 && (
                                    <div>
                                      <div className="font-semibold text-slate-500 uppercase tracking-wider mb-1">
                                        Workflow Steps
                                      </div>
                                      <ul className="space-y-0.5">
                                        {m.flowSteps.map((step, sIdx) => (
                                          <li key={sIdx}>
                                            <span className="text-indigo-600 font-semibold">
                                              {String(step.node || step.step || `Step ${sIdx + 1}`)}
                                            </span>
                                            {step.status ? ` [${step.status}]` : ''}
                                            {step.message || step.detail
                                              ? ` — ${step.message || step.detail}`
                                              : ''}
                                          </li>
                                        ))}
                                      </ul>
                                    </div>
                                  )}
                                  {m.toolEvents && m.toolEvents.length > 0 && (
                                    <div>
                                      <div className="font-semibold text-slate-500 uppercase tracking-wider mb-1">
                                        Tool Events
                                      </div>
                                      <pre className="whitespace-pre-wrap break-all">
                                        {JSON.stringify(m.toolEvents, null, 2)}
                                      </pre>
                                    </div>
                                  )}
                                </div>
                              )}
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  </div>
                )
              })}
              {sending && <div className="text-xs text-slate-400 animate-pulse">Thinking...</div>}
              <div ref={chatEndRef} />
            </div>

            <form
              onSubmit={handleSend}
              className="p-4 bg-white border-t border-slate-200 flex gap-2 shrink-0"
            >
              <input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask about VPN policy, leave balance, or open a ticket..."
                className="flex-1 rounded-xl border border-slate-300 px-4 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
              <button
                type="submit"
                disabled={sending}
                className="bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 text-white px-4 py-2.5 rounded-xl flex items-center gap-2 text-sm font-medium"
              >
                <Send className="h-4 w-4" /> Send
              </button>
            </form>
          </div>
        )}

        {tab === 'tickets' && (
          <div className="flex-1 overflow-y-auto p-6">
            <h2 className="font-semibold text-slate-800 text-lg mb-4">Tickets Dashboard</h2>
            <div className="bg-white rounded-xl border border-slate-200 overflow-hidden shadow-sm">
              <table className="w-full text-sm text-left">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                  <tr>
                    <th className="px-4 py-3 font-medium">Ticket ID</th>
                    <th className="px-4 py-3 font-medium">Team</th>
                    <th className="px-4 py-3 font-medium">Subject</th>
                    <th className="px-4 py-3 font-medium">Priority</th>
                    <th className="px-4 py-3 font-medium">Status</th>
                    <th className="px-4 py-3 font-medium">Assignee</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {tickets.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="px-4 py-8 text-center text-slate-400">
                        No tickets found (or API offline).
                      </td>
                    </tr>
                  ) : (
                    tickets.map((t) => (
                      <tr key={t.ticket_id} className="hover:bg-slate-50">
                        <td className="px-4 py-3 font-mono text-xs font-semibold text-indigo-600">
                          {t.ticket_id}
                        </td>
                        <td className="px-4 py-3">{t.support_team}</td>
                        <td className="px-4 py-3">{t.subject}</td>
                        <td className="px-4 py-3">{t.priority}</td>
                        <td className="px-4 py-3">
                          <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-slate-100 text-slate-700">
                            {t.status}
                          </span>
                        </td>
                        <td className="px-4 py-3 text-slate-500">{t.assigned_to || 'Unassigned'}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === 'polisher' && (
          <div className="flex-1 overflow-y-auto p-6 space-y-6">
            <div>
              <h2 className="font-semibold text-slate-800 text-lg">Document Polisher</h2>
              <p className="text-sm text-slate-500">
                Upload a <code>.md</code>, <code>.txt</code>, or <code>.docx</code> draft to run the
                HITL <strong>Plan → Approve → Execute → Review → Judge → Grounding</strong> workflow.
              </p>
            </div>

            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
              <div className="flex flex-wrap items-center gap-4">
                <label className="flex items-center gap-2 px-4 py-2.5 rounded-lg border border-dashed border-slate-300 hover:border-indigo-400 cursor-pointer text-sm text-slate-700 bg-slate-50">
                  <Upload className="h-4 w-4 text-indigo-600" />
                  <span>{docFile ? docFile.name : 'Choose .md, .txt, or .docx file'}</span>
                  <input
                    type="file"
                    accept=".md,.txt,.docx"
                    className="hidden"
                    onChange={(e) => setDocFile(e.target.files?.[0] || null)}
                  />
                </label>

                <select
                  value={docTone}
                  onChange={(e) => setDocTone(e.target.value)}
                  className="rounded-lg border border-slate-300 px-3 py-2.5 text-sm bg-white"
                >
                  <option value="formal_corporate">Formal Corporate</option>
                  <option value="concise_executive">Concise Executive</option>
                  <option value="technical_sop">Technical SOP</option>
                </select>

                <button
                  type="button"
                  disabled={!docFile || docStatus === 'planning' || docStatus === 'executing'}
                  onClick={handleStartPlan}
                  className="inline-flex items-center gap-2 bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 text-white px-4 py-2.5 rounded-lg text-sm font-medium"
                >
                  {docStatus === 'planning' ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Play className="h-4 w-4" />
                  )}
                  Generate Plan
                </button>
              </div>

              {docError && (
                <div className="rounded-lg bg-rose-50 border border-rose-200 text-rose-700 px-3 py-2 text-sm">
                  {docError}
                </div>
              )}
            </div>

            {docStatus === 'awaiting_approval' && (
              <div className="bg-amber-50 rounded-xl border border-amber-200 p-5 space-y-3">
                <div className="flex items-center gap-2 text-amber-900 font-semibold text-sm">
                  <ShieldCheck className="h-4 w-4" /> Human Review: Confirm Edit Plan
                </div>
                {docPlan.length > 0 ? (
                  <ul className="list-disc pl-5 text-sm text-amber-900 space-y-1">
                    {docPlan.map((step, i) => (
                      <li key={i}>{step}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-sm text-amber-800">Plan generated. Ready to execute.</p>
                )}
                <div className="flex gap-2 pt-2">
                  <button
                    type="button"
                    onClick={() => handleExecuteDecision(true)}
                    className="inline-flex items-center gap-1.5 bg-emerald-600 hover:bg-emerald-700 text-white px-4 py-2 rounded-lg text-sm font-medium"
                  >
                    <CheckCircle2 className="h-4 w-4" /> Approve &amp; Execute
                  </button>
                  <button
                    type="button"
                    onClick={() => handleExecuteDecision(false)}
                    className="inline-flex items-center gap-1.5 bg-white hover:bg-rose-50 text-rose-700 border border-rose-200 px-4 py-2 rounded-lg text-sm font-medium"
                  >
                    <XCircle className="h-4 w-4" /> Reject
                  </button>
                </div>
              </div>
            )}

            {docEvents.length > 0 && (
              <div className="bg-white rounded-xl border border-slate-200 p-4 space-y-2 shadow-sm">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Live Pipeline Events
                </div>
                <ul className="space-y-1 text-xs font-mono text-slate-700">
                  {docEvents.map((evt, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <span className="text-indigo-500">&bull;</span>
                      <span>{evt}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {docStatus === 'completed' && docResult && (
              <div className="bg-white rounded-xl border border-emerald-200 p-5 shadow-sm space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-emerald-700 font-semibold">
                    <CheckCircle2 className="h-5 w-5" /> Polishing Complete
                  </div>
                  {docJobId && (
                    <a
                      href={getDocumentDownloadUrl(docJobId)}
                      className="inline-flex items-center gap-1.5 bg-indigo-600 hover:bg-indigo-700 text-white px-3.5 py-2 rounded-lg text-xs font-medium"
                    >
                      <Download className="h-3.5 w-3.5" /> Download Polished File
                    </a>
                  )}
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-sm">
                  <div className="rounded-lg bg-slate-50 p-3 border border-slate-200">
                    <div className="text-xs text-slate-500">Judge Score</div>
                    <div className="font-semibold text-slate-900">
                      {String(docResult.judge_score ?? 'N/A')}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3 border border-slate-200">
                    <div className="text-xs text-slate-500">Grounding Verified</div>
                    <div className="font-semibold text-slate-900">
                      {docResult.grounding_verified ? 'Yes' : 'Needs Review'}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3 border border-slate-200">
                    <div className="text-xs text-slate-500">Revisions</div>
                    <div className="font-semibold text-slate-900">
                      {String(docResult.revision_count ?? 1)}
                    </div>
                  </div>
                </div>

                {typeof docResult.polished_text === 'string' && docResult.polished_text && (
                  <div>
                    <div className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-1">
                      Polished Output Preview
                    </div>
                    <pre className="bg-slate-50 border border-slate-200 rounded-lg p-3 text-xs whitespace-pre-wrap max-h-80 overflow-y-auto font-sans text-slate-800">
                      {docResult.polished_text}
                    </pre>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {tab === 'logs' && (
          <div className="flex-1 overflow-y-auto p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-semibold text-slate-800 text-lg">Observability &amp; Analytics</h2>
                <p className="text-xs text-slate-500">
                  Real-time tool usage, token/cost estimates, process breakdown, and structured logs
                </p>
              </div>
              <button
                type="button"
                onClick={loadLogs}
                className="inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg bg-white border border-slate-300 hover:bg-slate-50 text-slate-700 font-medium"
              >
                <RefreshCw className="h-3.5 w-3.5" /> Refresh Data
              </button>
            </div>

            <ObservabilityDashboard logs={parsedLogs} sessionMetrics={sessionMetrics} />

            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h3 className="text-sm font-semibold text-slate-800">
                  Structured Event Log ({filteredLogs.length} / {parsedLogs.length})
                </h3>
                <div className="flex items-center gap-2">
                  <div className="relative">
                    <Search className="h-3.5 w-3.5 text-slate-400 absolute left-2.5 top-2.5" />
                    <input
                      value={logSearch}
                      onChange={(e) => setLogSearch(e.target.value)}
                      placeholder="Filter logs..."
                      className="pl-8 pr-3 py-1.5 text-xs rounded-lg border border-slate-300 bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500"
                    />
                  </div>
                  <select
                    value={logLevel}
                    onChange={(e) => setLogLevel(e.target.value)}
                    className="text-xs rounded-lg border border-slate-300 px-2.5 py-1.5 bg-white"
                  >
                    <option value="ALL">All Levels</option>
                    <option value="INFO">INFO</option>
                    <option value="WARNING">WARNING</option>
                    <option value="ERROR">ERROR</option>
                  </select>
                </div>
              </div>

              <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-auto max-h-[420px]">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200 sticky top-0">
                    <tr>
                      <th className="px-3 py-2.5 font-medium whitespace-nowrap">Time</th>
                      <th className="px-3 py-2.5 font-medium">Level</th>
                      <th className="px-3 py-2.5 font-medium">Logger / Node</th>
                      <th className="px-3 py-2.5 font-medium">Employee</th>
                      <th className="px-3 py-2.5 font-medium">Message</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {filteredLogs.length === 0 ? (
                      <tr>
                        <td colSpan={5} className="px-4 py-10 text-center text-slate-400">
                          No matching log entries found.
                        </td>
                      </tr>
                    ) : (
                      filteredLogs.map((entry, idx) => (
                        <tr key={idx} className="hover:bg-slate-50 align-top">
                          <td className="px-3 py-2 font-mono text-[11px] text-slate-500 whitespace-nowrap">
                            {entry.timestamp
                              ? entry.timestamp.split('T')[1]?.slice(0, 8) || entry.timestamp
                              : '—'}
                          </td>
                          <td className="px-3 py-2 whitespace-nowrap">
                            <span
                              className={`inline-flex px-2 py-0.5 rounded-full text-[10px] font-semibold border ${levelBadge(entry.level)}`}
                            >
                              {entry.level || 'INFO'}
                            </span>
                          </td>
                          <td className="px-3 py-2 font-mono text-[11px] text-indigo-700 whitespace-nowrap">
                            {entry.node || entry.tool || entry.logger || '—'}
                          </td>
                          <td className="px-3 py-2 font-mono text-[11px] text-slate-600 whitespace-nowrap">
                            {entry.employee_id || '—'}
                          </td>
                          <td className="px-3 py-2 text-slate-800">
                            <div>{entry.message}</div>
                            {typeof entry.latency_ms === 'number' && (
                              <span className="inline-block mt-0.5 text-[10px] font-mono text-emerald-700 bg-emerald-50 px-1.5 py-0.5 rounded">
                                {entry.latency_ms} ms
                              </span>
                            )}
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Slide-over KB Source Viewer Drawer */}
      {activeDoc && (
        <aside className="w-[420px] border-l border-slate-200 bg-white flex flex-col h-screen shrink-0 shadow-lg">
          <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
            <div className="min-w-0">
              <div className="font-semibold text-sm text-slate-800 truncate">{activeDoc.title}</div>
              {activeDoc.anchor && (
                <div className="text-[11px] text-indigo-600 font-mono truncate">
                  #{activeDoc.anchor}
                </div>
              )}
            </div>
            <button
              type="button"
              onClick={() => setActiveDoc(null)}
              className="p-1 rounded hover:bg-slate-100"
              aria-label="Close document viewer"
            >
              <X className="h-4 w-4 text-slate-500" />
            </button>
          </div>
          <div className="flex-1 overflow-y-auto p-4 text-sm leading-relaxed text-slate-700 space-y-2">
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              components={{
                h1: ({ children }) => <h1 className="text-lg font-bold text-slate-900 mt-3 mb-1">{children}</h1>,
                h2: ({ children }) => <h2 className="text-base font-semibold text-slate-900 mt-3 mb-1">{children}</h2>,
                h3: ({ children }) => <h3 className="text-sm font-semibold text-slate-800 mt-2 mb-1">{children}</h3>,
                ul: ({ children }) => <ul className="list-disc pl-5 space-y-1">{children}</ul>,
                ol: ({ children }) => <ol className="list-decimal pl-5 space-y-1">{children}</ol>,
                code: ({ children }) => (
                  <code className="px-1 py-0.5 rounded bg-slate-100 font-mono text-xs">{children}</code>
                ),
              }}
            >
              {activeDoc.content}
            </ReactMarkdown>
          </div>
        </aside>
      )}
    </div>
  )
}