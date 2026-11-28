import type { ReactNode } from 'react'

export function MainHeader({
  title,
  subtitle,
  action,
}: {
  title: string
  subtitle?: string
  action?: ReactNode
}) {
  return (
    <header className="flex h-16 shrink-0 items-center justify-between border-b border-[#E2E6ED] bg-white px-6">
      <div className="min-w-0 pr-4">
        <h1 className="truncate text-sm font-bold text-[#172033] tracking-tight">{title}</h1>
        {subtitle && <p className="mt-0.5 truncate text-xs text-[#64748B]">{subtitle}</p>}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </header>
  )
}
