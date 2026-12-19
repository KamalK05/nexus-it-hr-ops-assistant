import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { X } from 'lucide-react'

export interface ActiveKbDoc {
  title: string
  anchor?: string
  content: string
}

interface KbDocDrawerProps {
  doc: ActiveKbDoc
  onClose: () => void
}

export default function KbDocDrawer({ doc, onClose }: KbDocDrawerProps) {
  return (
    <aside className="w-[420px] border-l border-slate-200 bg-white flex flex-col h-screen shrink-0 shadow-lg">
      <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
        <div className="min-w-0">
          <div className="font-semibold text-sm text-slate-800 truncate">{doc.title}</div>
          {doc.anchor && (
            <div className="text-[11px] text-indigo-600 font-mono truncate">
              #{doc.anchor}
            </div>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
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
            h1: ({ children }) => (
              <h1 className="text-lg font-bold text-slate-900 mt-3 mb-1">{children}</h1>
            ),
            h2: ({ children }) => (
              <h2 className="text-base font-semibold text-slate-900 mt-3 mb-1">{children}</h2>
            ),
            h3: ({ children }) => (
              <h3 className="text-sm font-semibold text-slate-800 mt-2 mb-1">{children}</h3>
            ),
            ul: ({ children }) => <ul className="list-disc pl-5 space-y-1">{children}</ul>,
            ol: ({ children }) => <ol className="list-decimal pl-5 space-y-1">{children}</ol>,
            code: ({ children }) => (
              <code className="px-1 py-0.5 rounded bg-slate-100 font-mono text-xs">{children}</code>
            ),
          }}
        >
          {doc.content}
        </ReactMarkdown>
      </div>
    </aside>
  )
}