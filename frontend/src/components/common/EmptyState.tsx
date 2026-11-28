import type { ReactNode } from 'react'

export function EmptyState({
  icon,
  title,
  description,
}: {
  icon: ReactNode
  title: string
  description: string
}) {
  return (
    <div className="flex min-h-64 flex-col items-center justify-center px-8 text-center">
      <div className="mb-4 grid h-12 w-12 place-items-center rounded-xl border border-[#E2E6ED] bg-[#F7F8FA] text-[#3156A5]">
        {icon}
      </div>
      <h2 className="text-base font-semibold text-[#172033]">{title}</h2>
      <p className="mt-1 max-w-sm text-sm leading-6 text-[#64748B]">{description}</p>
    </div>
  )
}
