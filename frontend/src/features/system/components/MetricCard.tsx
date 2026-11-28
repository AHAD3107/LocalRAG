import type { LucideIcon } from 'lucide-react'

export function MetricCard({
  title,
  value,
  detail,
  icon: Icon,
  progress,
}: {
  title: string
  value: string
  detail: string
  icon: LucideIcon
  progress?: number | null
}) {
  return (
    <article className="rounded-xl border border-[#E2E6ED] bg-white p-4 shadow-[0_1px_2px_rgba(23,32,51,0.02)]">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-xs font-medium text-[#64748B]">{title}</p>
          <p className="mt-2 text-2xl font-semibold tracking-tight text-[#172033]">{value}</p>
          <p className="mt-1 truncate text-xs text-[#94A3B8]">{detail}</p>
        </div>
        <div className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-[#EEF3FC] text-[#3156A5]">
          <Icon size={18} />
        </div>
      </div>
      {progress != null && (
        <div className="mt-4 h-1.5 overflow-hidden rounded-full bg-[#EEF1F5]">
          <div
            className="h-full rounded-full bg-[#3156A5] transition-[width] duration-500"
            style={{ width: `${Math.min(100, Math.max(0, progress))}%` }}
          />
        </div>
      )}
    </article>
  )
}
