import type { Ticket } from '../lib/api'

interface TicketsTabProps {
  tickets: Ticket[]
}

export default function TicketsTab({ tickets }: TicketsTabProps) {
  return (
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
  )
}