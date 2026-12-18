const API_BASE = import.meta.env.VITE_API_URL || ''

export interface HealthResponse {
  status: string
  jira_configured: boolean
  jira_enabled: boolean
  embedded_batch_worker: boolean
}

export interface TokenSummary {
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
}

export interface EvidenceArticle {
  title?: string
  filename?: string
  local_path?: string
  section?: string
  snippet?: string
  score?: number
}

export interface ToolEvent {
  tool_name?: string
  status?: string
  payload?: Record<string, unknown>
  [key: string]: unknown
}

export interface FlowStep {
  node?: string
  step?: string
  status?: string
  message?: string
  detail?: string
  [key: string]: unknown
}

export interface ChatResponse {
  thread_id: string
  reply: string
  employee_id?: string | null
  last_intent?: string | null
  last_created_ticket?: Record<string, unknown> | null
  tools_used: string[]
  token_usage: TokenSummary
  token_info: TokenSummary
  evidence: EvidenceArticle[]
  new_tool_events: ToolEvent[]
  flow_steps: FlowStep[]
}

export interface Employee {
  employee_id: string
  full_name: string
  department?: string
  email?: string
  role?: string
  working_today?: boolean
  active_ticket_count?: number
}

export interface Ticket {
  ticket_id: string
  employee_id: string
  support_team: string
  category?: string
  priority: string
  status: string
  subject: string
  assigned_to?: string | null
  jira_issue_key?: string | null
}

export interface KbDocResponse {
  found: boolean
  filename?: string
  relative_path?: string
  content?: string
  error?: string
}

export function normalizeKbPath(rawPath: string): { file: string; anchor?: string } {
  const [beforeHash, anchor] = rawPath.split('#')
  const cleaned = beforeHash.replace(/\\/g, '/').trim()
  const marker = '/data/kb_docs/'
  if (cleaned.includes(marker)) {
    return { file: cleaned.split(marker).pop() || cleaned, anchor }
  }
  const parts = cleaned.split('/').filter(Boolean)
  return { file: parts[parts.length - 1] || cleaned, anchor }
}

export async function checkHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/v1/health`)
  if (!res.ok) throw new Error('API health check failed')
  return res.json()
}

export async function fetchEmployees(): Promise<Employee[]> {
  const res = await fetch(`${API_BASE}/api/v1/employees`)
  if (!res.ok) throw new Error('Failed to load employees')
  return res.json()
}

export async function fetchTickets(): Promise<Ticket[]> {
  const res = await fetch(`${API_BASE}/api/v1/tickets`)
  if (!res.ok) throw new Error('Failed to load tickets')
  return res.json()
}

export async function sendChatMessage(
  threadId: string,
  message: string,
  employeeId?: string,
): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/api/v1/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      thread_id: threadId,
      message,
      employee_id: employeeId || undefined,
    }),
  })
  if (!res.ok) throw new Error(`Chat error (${res.status})`)
  return res.json()
}

export async function fetchKbDoc(docPath: string): Promise<KbDocResponse> {
  const { file } = normalizeKbPath(docPath)
  const encoded = file.split('/').map(encodeURIComponent).join('/')
  const res = await fetch(`${API_BASE}/api/v1/kb/docs/${encoded}`)
  if (!res.ok) throw new Error(`Failed to load KB doc (${res.status})`)
  return res.json()
}

export async function fetchDailyLogs(employeeId?: string): Promise<string> {
  const qs = employeeId ? `?employee_id=${encodeURIComponent(employeeId)}` : ''
  const res = await fetch(`${API_BASE}/api/v1/logs${qs}`)
  if (!res.ok) throw new Error(`Failed to load logs (${res.status})`)
  return res.text()
}

export function getDocumentDownloadUrl(jobId: string): string {
  return `${API_BASE}/api/v1/documents/${encodeURIComponent(jobId)}/download`
}

export async function streamNdjson(
  path: string,
  body: BodyInit,
  onEvent: (event: Record<string, unknown>) => void,
  headers?: HeadersInit,
): Promise<void> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers,
    body,
  })
  if (!res.ok || !res.body) {
    throw new Error(`Stream request failed (${res.status})`)
  }
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() || ''
    for (const line of lines) {
      const trimmed = line.trim()
      if (!trimmed) continue
      onEvent(JSON.parse(trimmed))
    }
  }
  if (buffer.trim()) {
    onEvent(JSON.parse(buffer.trim()))
  }
}
