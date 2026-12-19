import { useMemo, useState } from 'react'
import { RefreshCw, Search } from 'lucide-react'
import ObservabilityDashboard, {
  type ParsedLog,
  type SessionTurnMetric,
} from './ObservabilityDashboard'

interface LogsTabProps {
  rawLogs: string
  sessionMetrics: SessionTurnMetric[]
  onRefresh: () => void
}

function levelBadge(level?: string) {
  const l = (level || 'INFO').toUpperCase()
  if (l === 'ERROR' || l === 'CRITICAL') return 'bg-rose-100 text-rose-700 border-rose-200'
  if (l === 'WARNING' || l === 'WARN') return 'bg-amber-100 text-amber-800 border-amber-200'
  return 'bg-emerald-50 text-emerald-700 border-emerald-200'
}

export default function LogsTab({ rawLogs, sessionMetrics, onRefresh }: LogsTabProps) {
  const [logSearch, setLogSearch] = useState('')
  const [logLevel, setLogLevel] = useState('ALL')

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

  return (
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
          onClick={onRefresh}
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
  )
}