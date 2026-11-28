import { useQuery } from '@tanstack/react-query'
import {
  Clock3,
  FileText,
  History,
  Menu,
  MessageSquarePlus,
  PanelLeftClose,
  Search,
  Settings,
  Sparkles,
  Activity,
  GraduationCap,
  BookOpen,
} from 'lucide-react'
import { NavLink, useNavigate } from 'react-router-dom'
import { getDocuments } from '@/lib/api-client'
import { cn } from '@/lib/utils'
import { ConnectionStatus } from '@/components/common/ConnectionStatus'
import { Button } from '@/components/ui/Button'
import { useChatHistory } from '@/context/ChatHistoryContext'

const navItems = [
  { to: '/', label: 'Chat', icon: History },
  { to: '/study-room', label: 'Study Room', icon: BookOpen },
  { to: '/study', label: 'Quiz Generator', icon: GraduationCap },
  { to: '/documents', label: 'Documents', icon: FileText },
  { to: '/history', label: 'History', icon: Clock3 },
  { to: '/system', label: 'System Monitor', icon: Activity },
  { to: '/settings', label: 'Settings', icon: Settings },
]

export function Sidebar({
  collapsed,
  onToggle,
  onOpenCommandPalette,
}: {
  collapsed: boolean
  onToggle: () => void
  onOpenCommandPalette?: () => void
}) {
  const navigate = useNavigate()
  const { createSession } = useChatHistory()
  const documents = useQuery({
    queryKey: ['documents'],
    queryFn: getDocuments,
  })

  return (
    <aside
      className={cn(
        'flex h-full shrink-0 flex-col border-r border-[#E2E6ED] bg-white transition-[width] duration-200',
        collapsed ? 'w-[68px]' : 'w-[240px]',
      )}
    >
      <div className="flex h-16 shrink-0 items-center justify-between border-b border-[#E2E6ED] px-4">
        <button
          type="button"
          onClick={() => navigate('/')}
          className="flex min-w-0 items-center gap-2.5 text-left"
          aria-label="Go to chat"
        >
          <span className="grid h-8 w-8 shrink-0 place-items-center rounded-xl bg-[#3156A5] text-white shadow-xs">
            <Sparkles size={16} />
          </span>
          {!collapsed && (
            <span className="text-sm font-bold tracking-tight text-[#172033]">LocalRAG</span>
          )}
        </button>
        <Button
          variant="ghost"
          size="icon"
          onClick={onToggle}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          className="h-8 w-8"
        >
          {collapsed ? <Menu size={17} /> : <PanelLeftClose size={17} />}
        </Button>
      </div>

      <div className="mt-3 px-3 space-y-1.5">
        <Button
          variant="primary"
          className={cn('w-full h-9 text-xs font-semibold shadow-xs', collapsed && 'px-0')}
          onClick={() => {
            createSession()
            navigate('/')
          }}
        >
          <MessageSquarePlus size={16} />
          {!collapsed && 'New chat'}
        </Button>

        <button
          type="button"
          onClick={() => {
            if (onOpenCommandPalette) onOpenCommandPalette()
            else window.dispatchEvent(new CustomEvent('open-command-palette'))
          }}
          className={cn(
            'w-full flex items-center justify-between rounded-lg border border-[#E2E6ED] bg-[#F8FAFC] py-1.5 text-xs text-[#64748B] hover:border-[#3156A5] hover:bg-white hover:text-[#172033] transition-colors',
            collapsed ? 'justify-center px-0' : 'px-2.5'
          )}
          title="Quick Search (Ctrl+K)"
        >
          <div className="flex items-center gap-2">
            <Search size={14} className="text-[#94A3B8]" />
            {!collapsed && <span>Quick Search...</span>}
          </div>
          {!collapsed && (
            <kbd className="rounded border border-[#E2E6ED] bg-white px-1.5 py-0.2 font-mono text-[9px] font-bold text-[#64748B]">
              Ctrl K
            </kbd>
          )}
        </button>
      </div>

      <nav className="mt-5 space-y-1 px-3" aria-label="Primary navigation">
        {navItems.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.to === '/'}
            className={({ isActive }) =>
              cn(
                'flex h-10 items-center gap-3 rounded-lg px-3 text-sm font-medium transition-colors',
                isActive
                  ? 'bg-[#EEF3FC] text-[#3156A5]'
                  : 'text-[#64748B] hover:bg-[#F7F8FA] hover:text-[#172033]',
              )
            }
            title={collapsed ? item.label : undefined}
          >
            <item.icon size={17} />
            {!collapsed && item.label}
          </NavLink>
        ))}
      </nav>

      {!collapsed && (
        <>
          <div className="mt-6 px-4">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#94A3B8]">
                Document library
              </span>
              <span className="text-xs text-[#94A3B8]">{documents.data?.length ?? 0}</span>
            </div>
            <div className="space-y-1">
              {documents.isLoading && (
                <div className="rounded-lg px-2 py-2 text-xs text-[#94A3B8]">Loading documents...</div>
              )}
              {documents.isError && (
                <div className="rounded-lg px-2 py-2 text-xs text-rose-600">Could not load documents</div>
              )}
              {documents.data?.map((document) => (
                <button
                  key={document.document_id}
                  type="button"
                  onClick={() => navigate(`/documents/${document.document_id}`)}
                  className="flex w-full items-center gap-2 rounded-lg px-2 py-2 text-left text-xs text-[#64748B] hover:bg-[#F7F8FA] hover:text-[#172033]"
                  title={document.filename}
                >
                  <FileText size={14} className="shrink-0" />
                  <span className="truncate">{document.filename}</span>
                </button>
              ))}
              {!documents.isLoading && documents.data?.length === 0 && (
                <button
                  type="button"
                  onClick={() => navigate('/documents')}
                  className="flex w-full items-center gap-2 rounded-lg px-2 py-2 text-left text-xs text-[#64748B] hover:bg-[#F7F8FA]"
                >
                  <Search size={14} />
                  Add your first PDF
                </button>
              )}
            </div>
          </div>
        </>
      )}

      <div className="mt-auto border-t border-[#E2E6ED] p-3">
        {collapsed ? (
          <div className="flex justify-center">
            <ConnectionStatus compact />
          </div>
        ) : (
          <ConnectionStatus />
        )}
      </div>
    </aside>
  )
}
