import type { ReactNode } from 'react'
import { Search } from 'lucide-react'

export function MainHeader({
  title,
  subtitle,
  action,
}: {
  title: string
  subtitle?: string
  action?: ReactNode
}) {
  const triggerCommandPalette = () => {
    window.dispatchEvent(new CustomEvent('open-command-palette'))
  }

  return (
    <header className="flex h-16 shrink-0 items-center justify-between border-b border-[#E2E6ED] bg-white px-6">
      <div className="flex items-center gap-4 min-w-0 pr-4">
        <div className="min-w-0">
          <h1 className="truncate text-sm font-bold text-[#172033] tracking-tight">{title}</h1>
          {subtitle && <p className="mt-0.5 truncate text-xs text-[#64748B]">{subtitle}</p>}
        </div>
      </div>

      <div className="flex items-center gap-3 shrink-0">
        {/* Quick Search Spotlight Trigger */}
        <button
          type="button"
          onClick={triggerCommandPalette}
          className="hidden sm:flex items-center gap-2 rounded-xl border border-[#E2E6ED] bg-[#F8FAFC] px-3 py-1.5 text-xs text-[#64748B] transition-all hover:border-[#3156A5] hover:bg-white hover:text-[#172033] shadow-2xs"
          title="Open Command Palette (Ctrl+K)"
        >
          <Search size={14} className="text-[#94A3B8]" />
          <span>Quick search or jump to...</span>
          <kbd className="ml-1 rounded border border-[#E2E6ED] bg-white px-1.5 py-0.2 font-mono text-[10px] font-bold text-[#64748B]">
            Ctrl K
          </kbd>
        </button>

        {/* Offline Engine Badge */}
        <div className="hidden lg:flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-800">
          <span className="h-1.5 w-1.5 rounded-full bg-emerald-500 animate-pulse" />
          <span>Local Ollama</span>
        </div>

        {action && <div>{action}</div>}
      </div>
    </header>
  )
}
