import { useEffect, useState } from 'react'
import {
  Activity,
  Bot,
  FileText,
  ScrollText,
  Ticket as TicketIcon,
} from 'lucide-react'
import {
  checkHealth,
  fetchDailyLogs,
  fetchKbDoc,
  fetchTickets,
  normalizeKbPath,
  type HealthResponse,
  type Ticket,
} from './lib/api'
import ChatTab, { type ChatMsg } from './components/ChatTab'
import KbDocDrawer, { type ActiveKbDoc } from './components/KbDocDrawer'
import LogsTab from './components/LogsTab'
import PolisherTab from './components/PolisherTab'
import TicketsTab from './components/TicketsTab'
import type { SessionTurnMetric } from './components/ObservabilityDashboard'

type Tab = 'chat' | 'tickets' | 'polisher' | 'logs'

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
  const [tickets, setTickets] = useState<Ticket[]>([])
  const [rawLogs, setRawLogs] = useState('')
  const [activeDoc, setActiveDoc] = useState<ActiveKbDoc | null>(null)
  const [threadId] = useState(() => createThreadId())

  useEffect(() => {
    checkHealth()
      .then((res) => {
        setHealth(res)
        setApiOnline(true)
      })
      .catch(() => setApiOnline(false))
  }, [])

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
          <ChatTab
            threadId={threadId}
            messages={messages}
            setMessages={setMessages}
            setSessionMetrics={setSessionMetrics}
            onOpenKbDoc={openKbDoc}
          />
        )}

        {tab === 'tickets' && <TicketsTab tickets={tickets} />}

        {tab === 'polisher' && <PolisherTab />}

        {tab === 'logs' && (
          <LogsTab
            rawLogs={rawLogs}
            sessionMetrics={sessionMetrics}
            onRefresh={loadLogs}
          />
        )}
      </main>

      {/* Slide-over KB Source Viewer Drawer */}
      {activeDoc && <KbDocDrawer doc={activeDoc} onClose={() => setActiveDoc(null)} />}
    </div>
  )
}