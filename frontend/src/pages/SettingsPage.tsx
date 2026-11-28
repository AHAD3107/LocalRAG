import { Database, SlidersHorizontal, Wifi } from 'lucide-react'
import { useQuery } from '@tanstack/react-query'
import { getReadyStatus } from '@/lib/api-client'
import { MainHeader } from '@/components/layout/MainHeader'

function SettingRow({
  label,
  value,
  note,
}: {
  label: string
  value: string
  note: string
}) {
  return (
    <div className="flex items-start justify-between gap-6 border-b border-[#E2E6ED] py-4 last:border-0">
      <div>
        <p className="text-sm font-medium text-[#172033]">{label}</p>
        <p className="mt-1 text-xs leading-5 text-[#94A3B8]">{note}</p>
      </div>
      <code className="shrink-0 rounded-md bg-[#F7F8FA] px-2 py-1 text-xs text-[#64748B]">{value}</code>
    </div>
  )
}

export function SettingsPage() {
  const ready = useQuery({
    queryKey: ['ready'],
    queryFn: getReadyStatus,
  })

  return (
    <div className="flex h-full flex-col bg-white">
      <MainHeader title="Settings" subtitle="Backend and environment configuration" />
      <div className="flex-1 overflow-y-auto p-6">
        <div className="mx-auto max-w-3xl space-y-5">
          <section className="rounded-xl border border-[#E2E6ED] p-5">
            <div className="mb-2 flex items-center gap-2">
              <Wifi size={17} className="text-[#3156A5]" />
              <h2 className="text-sm font-semibold text-[#172033]">Backend connection</h2>
            </div>
            <SettingRow
              label="API address"
              value="/api"
              note="Development requests are proxied to the FastAPI server."
            />
            <SettingRow
              label="Ollama readiness"
              value={ready.isLoading ? 'checking' : ready.isSuccess ? String(ready.data.ollama) : 'unknown'}
              note="Reported by the backend /ready endpoint."
            />
          </section>

          <section className="rounded-xl border border-[#E2E6ED] p-5">
            <div className="mb-2 flex items-center gap-2">
              <SlidersHorizontal size={17} className="text-[#3156A5]" />
              <h2 className="text-sm font-semibold text-[#172033]">Runtime settings</h2>
            </div>
            <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs leading-5 text-amber-800">
              Model, chunking, retrieval, and temperature settings are environment-backed in the backend.
              They are not runtime-editable in this phase.
            </div>
          </section>

          <section className="rounded-xl border border-[#E2E6ED] p-5">
            <div className="mb-2 flex items-center gap-2">
              <Database size={17} className="text-[#3156A5]" />
              <h2 className="text-sm font-semibold text-[#172033]">Index status</h2>
            </div>
            <SettingRow
              label="Indexed chunks"
              value={ready.isSuccess ? String(ready.data.indexed_chunks) : 'unknown'}
              note="Returned by /ready when Ollama and the persisted index are available."
            />
          </section>
        </div>
      </div>
    </div>
  )
}
