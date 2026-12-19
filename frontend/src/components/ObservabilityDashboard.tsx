import { useMemo } from 'react'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Activity, Clock, Cpu, DollarSign, Wrench } from 'lucide-react'

export interface ParsedLog {
  timestamp?: string
  level?: string
  logger?: string
  message?: string
  employee_id?: string
  node?: string
  tool?: string
  latency_ms?: number
  prompt_tokens?: number
  completion_tokens?: number
  total_tokens?: number
  [key: string]: unknown
}

export interface SessionTurnMetric {
  turn: string
  promptTokens: number
  completionTokens: number
  totalTokens: number
  costUsd: number
  tools: string[]
  intent?: string | null
}

// Estimated 2026 rates per 1M tokens (GPT-4o-mini baseline)
const PROMPT_COST_PER_M = 0.15
const COMPLETION_COST_PER_M = 0.6

const PIE_COLORS = ['#6366f1', '#10b981', '#f59e0b', '#0ea5e9', '#ec4899', '#64748b']

interface Props {
  logs: ParsedLog[]
  sessionMetrics: SessionTurnMetric[]
}

export default function ObservabilityDashboard({ logs, sessionMetrics }: Props) {
  const analytics = useMemo(() => {
    const toolMap = new Map<string, { count: number; totalLatency: number; latencySamples: number }>()
    const processMap = new Map<string, number>()
    let levelCounts = { INFO: 0, WARNING: 0, ERROR: 0 }
    let logPromptTokens = 0
    let logCompletionTokens = 0
    let totalLatency = 0
    let latencyCount = 0

    for (const entry of logs) {
      const lvl = (entry.level || 'INFO').toUpperCase()
      if (lvl === 'ERROR' || lvl === 'CRITICAL') levelCounts.ERROR += 1
      else if (lvl === 'WARNING' || lvl === 'WARN') levelCounts.WARNING += 1
      else levelCounts.INFO += 1

      if (entry.tool) {
        const msg = (entry.message || '').toLowerCase()
        const isCompletion = msg.includes('completed') || typeof entry.latency_ms === 'number'
        const prev = toolMap.get(entry.tool) || { count: 0, totalLatency: 0, latencySamples: 0 }
        if (msg.includes('started') || (!isCompletion && prev.count === 0) || isCompletion) {
          prev.count += 1
        }
        if (typeof entry.latency_ms === 'number') {
          prev.totalLatency += entry.latency_ms
          prev.latencySamples += 1
          totalLatency += entry.latency_ms
          latencyCount += 1
        }
        toolMap.set(entry.tool, prev)
      }

      const procKey = entry.node || (entry.logger ? entry.logger.replace('it_ops.', '') : 'other')
      processMap.set(procKey, (processMap.get(procKey) || 0) + 1)

      if (typeof entry.prompt_tokens === 'number') logPromptTokens += entry.prompt_tokens
      if (typeof entry.completion_tokens === 'number') logCompletionTokens += entry.completion_tokens
    }

    // Also include tool calls from the active browser session if not yet present in logs
    const sessionToolCounts = new Map<string, number>()
    for (const m of sessionMetrics) {
      for (const t of m.tools || []) {
        sessionToolCounts.set(t, (sessionToolCounts.get(t) || 0) + 1)
      }
    }
    for (const [toolName, sCount] of sessionToolCounts.entries()) {
      const existing = toolMap.get(toolName)
      if (!existing) {
        toolMap.set(toolName, { count: sCount, totalLatency: 0, latencySamples: 0 })
      } else if (sCount > existing.count) {
        existing.count = sCount
      }
    }

    // Merge session token counts with any token fields present in logs
    const sessionPrompt = sessionMetrics.reduce((acc, m) => acc + m.promptTokens, 0)
    const sessionCompletion = sessionMetrics.reduce((acc, m) => acc + m.completionTokens, 0)
    const totalPrompt = Math.max(logPromptTokens, sessionPrompt)
    const totalCompletion = Math.max(logCompletionTokens, sessionCompletion)
    const totalTokens = totalPrompt + totalCompletion
    const estCostUsd =
      (totalPrompt / 1_000_000) * PROMPT_COST_PER_M +
      (totalCompletion / 1_000_000) * COMPLETION_COST_PER_M

    const toolUsageData = Array.from(toolMap.entries())
      .map(([name, val]) => ({
        name,
        calls: val.count || val.latencySamples || 1,
        avgLatencyMs:
          val.latencySamples > 0 ? Math.round((val.totalLatency / val.latencySamples) * 10) / 10 : 0,
      }))
      .sort((a, b) => b.calls - a.calls)
      .slice(0, 8)

    const processData = Array.from(processMap.entries())
      .map(([name, value]) => ({ name, value }))
      .sort((a, b) => b.value - a.value)
      .slice(0, 6)

    const tokenTimelineData =
      sessionMetrics.length > 0
        ? sessionMetrics.map((m) => ({
            turn: m.turn,
            prompt: m.promptTokens,
            completion: m.completionTokens,
            costMicroUsd: Math.round(m.costUsd * 1_000_000) / 1_000,
          }))
        : [
            {
              turn: 'Today (logs)',
              prompt: totalPrompt,
              completion: totalCompletion,
              costMicroUsd: Math.round(estCostUsd * 1_000_000) / 1_000,
            },
          ]

    return {
      totalToolCalls: toolUsageData.reduce((s, d) => s + d.calls, 0),
      avgLatencyMs: latencyCount > 0 ? Math.round((totalLatency / latencyCount) * 10) / 10 : 0,
      totalPrompt,
      totalCompletion,
      totalTokens,
      estCostUsd,
      levelCounts,
      toolUsageData,
      processData,
      tokenTimelineData,
    }
  }, [logs, sessionMetrics])

  return (
    <div className="space-y-4">
      {/* KPI Row */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        <div className="bg-white rounded-xl border border-slate-200 p-3.5 shadow-sm">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Tool Calls</span>
            <Wrench className="h-3.5 w-3.5 text-indigo-500" />
          </div>
          <div className="text-xl font-bold text-slate-900 mt-1">{analytics.totalToolCalls}</div>
          <div className="text-[11px] text-slate-400">{analytics.toolUsageData.length} unique tools</div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-3.5 shadow-sm">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Avg Latency</span>
            <Clock className="h-3.5 w-3.5 text-emerald-500" />
          </div>
          <div className="text-xl font-bold text-slate-900 mt-1">{analytics.avgLatencyMs} ms</div>
          <div className="text-[11px] text-slate-400">From tool completion logs</div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-3.5 shadow-sm">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Total Tokens</span>
            <Cpu className="h-3.5 w-3.5 text-amber-500" />
          </div>
          <div className="text-xl font-bold text-slate-900 mt-1">
            {analytics.totalTokens.toLocaleString()}
          </div>
          <div className="text-[11px] text-slate-400 font-mono">
            {analytics.totalPrompt.toLocaleString()}↑ / {analytics.totalCompletion.toLocaleString()}↓
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-3.5 shadow-sm">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Est. Cost (USD)</span>
            <DollarSign className="h-3.5 w-3.5 text-sky-500" />
          </div>
          <div className="text-xl font-bold text-slate-900 mt-1">
            ${analytics.estCostUsd.toFixed(5)}
          </div>
          <div className="text-[11px] text-slate-400">Baseline: $0.15/$0.60 per 1M</div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-3.5 shadow-sm">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Health / Events</span>
            <Activity className="h-3.5 w-3.5 text-rose-500" />
          </div>
          <div className="text-xl font-bold text-slate-900 mt-1">{logs.length}</div>
          <div className="text-[11px] text-slate-400">
            {analytics.levelCounts.ERROR} err · {analytics.levelCounts.WARNING} warn
          </div>
        </div>
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Tool Usage Bar Chart */}
        <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
            Tool Usage
          </h3>
          <div className="h-52">
            {analytics.toolUsageData.length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-400">
                No tool calls recorded yet.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={analytics.toolUsageData} layout="vertical" margin={{ left: 10, right: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={{ fontSize: 11 }} allowDecimals={false} />
                  <YAxis dataKey="name" type="category" width={110} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="calls" name="Calls" fill="#6366f1" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        {/* Token Usage Area Chart */}
        <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
            Token Usage (Session / Today)
          </h3>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={analytics.tokenTimelineData} margin={{ left: 0, right: 12 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="turn" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Area
                  type="monotone"
                  dataKey="prompt"
                  name="Prompt"
                  stackId="1"
                  stroke="#6366f1"
                  fill="#818cf8"
                  fillOpacity={0.35}
                />
                <Area
                  type="monotone"
                  dataKey="completion"
                  name="Completion"
                  stackId="1"
                  stroke="#10b981"
                  fill="#34d399"
                  fillOpacity={0.35}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Processes Done Donut Chart */}
        <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
            Processes &amp; Nodes
          </h3>
          <div className="h-52">
            {analytics.processData.length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-400">
                No process events yet.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={analytics.processData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={42}
                    outerRadius={70}
                    paddingAngle={2}
                  >
                    {analytics.processData.map((_, idx) => (
                      <Cell key={idx} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: '10px' }} />
                </PieChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}