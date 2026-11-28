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
    <header className="flex h-[68px] shrink-0 items-center justify-between border-b border-[#E2E6ED] bg-white px-6">
      <div className="min-w-0">
        <h1 className="truncate text-[15px] font-semibold text-[#172033]">{title}</h1>
        {subtitle && <p className="mt-0.5 truncate text-xs text-[#94A3B8]">{subtitle}</p>}
      </div>
      {action}
    </header>
  )
}
