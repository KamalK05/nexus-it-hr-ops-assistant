import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  ChevronDown,
  ChevronUp,
  Cpu,
  FileText,
  GitBranch,
  Send,
  Wrench,
} from 'lucide-react'
import {
  normalizeKbPath,
  sendChatMessage,
  type EvidenceArticle,
  type FlowStep,
  type TokenSummary,
  type ToolEvent,
} from '../lib/api'
import type { SessionTurnMetric } from './ObservabilityDashboard'

export interface ChatMsg {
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

interface ChatTabProps {
  threadId: string
  messages: ChatMsg[]
  setMessages: React.Dispatch<React.SetStateAction<ChatMsg[]>>
  setSessionMetrics: React.Dispatch<React.SetStateAction<SessionTurnMetric[]>>
  onOpenKbDoc: (hrefOrPath: string) => void
}

export default function ChatTab({
  threadId,
  messages,
  setMessages,
  setSessionMetrics,
  onOpenKbDoc,
}: ChatTabProps) {
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const [expandedTrace, setExpandedTrace] = useState<Record<number, boolean>>({})
  const chatEndRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, sending])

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

  return (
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
                                  onClick={() => onOpenKbDoc(url)}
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
                              onClick={() => raw && onOpenKbDoc(raw)}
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
  )
}