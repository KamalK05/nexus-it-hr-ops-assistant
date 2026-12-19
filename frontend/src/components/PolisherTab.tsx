import { useState } from 'react'
import {
  CheckCircle2,
  Download,
  Loader2,
  Play,
  ShieldCheck,
  Upload,
  XCircle,
} from 'lucide-react'
import { getDocumentDownloadUrl, streamNdjson } from '../lib/api'

type DocStatus =
  | 'idle'
  | 'planning'
  | 'awaiting_approval'
  | 'executing'
  | 'completed'
  | 'cancelled'
  | 'error'

export default function PolisherTab() {
  const [docFile, setDocFile] = useState<File | null>(null)
  const [docTone, setDocTone] = useState('formal_corporate')
  const [docJobId, setDocJobId] = useState<string | null>(null)
  const [docStatus, setDocStatus] = useState<DocStatus>('idle')
  const [docEvents, setDocEvents] = useState<string[]>([])
  const [docPlan, setDocPlan] = useState<string[]>([])
  const [docResult, setDocResult] = useState<Record<string, unknown> | null>(null)
  const [docError, setDocError] = useState<string | null>(null)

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
      approved
        ? 'Plan approved — running Execute → Review → Judge → Grounding...'
        : 'Rejecting plan...',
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

  return (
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
  )
}