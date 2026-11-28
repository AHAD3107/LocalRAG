import { useState } from 'react'
import {
  Clock,
  MessageSquare,
  Search,
  Trash2,
  Download,
  ExternalLink,
  Edit2,
  Check,
  X,
  Sparkles,
} from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { MainHeader } from '@/components/layout/MainHeader'
import { EmptyState } from '@/components/common/EmptyState'
import { Button } from '@/components/ui/Button'
import { useChatHistory, type ChatSession } from '@/context/ChatHistoryContext'

function formatTimestamp(ts: number) {
  const date = new Date(ts)
  const now = Date.now()
  const diffSec = Math.floor((now - ts) / 1000)

  if (diffSec < 60) return 'Just now'
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`
  return date.toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function HistoryPage() {
  const navigate = useNavigate()
  const {
    sessions,
    activeSessionId,
    switchSession,
    deleteSession,
    renameSession,
    clearAllSessions,
  } = useChatHistory()

  const [searchTerm, setSearchTerm] = useState('')
  const [editingId, setEditingId] = useState<string | null>(null)
  const [editTitle, setEditTitle] = useState('')

  const filteredSessions = sessions.filter((s) => {
    if (!searchTerm.trim()) return true
    const term = searchTerm.toLowerCase()
    if (s.title.toLowerCase().includes(term)) return true
    return s.messages.some((m) => m.content.toLowerCase().includes(term))
  })

  const handleStartRename = (s: ChatSession, e: React.MouseEvent) => {
    e.stopPropagation()
    setEditingId(s.id)
    setEditTitle(s.title)
  }

  const handleSaveRename = (id: string, e: React.MouseEvent | React.FormEvent) => {
    e.stopPropagation()
    if (editTitle.trim()) {
      renameSession(id, editTitle.trim())
    }
    setEditingId(null)
  }

  const handleOpen = (id: string) => {
    switchSession(id)
    navigate('/')
  }

  const handleExportMarkdown = (s: ChatSession, e: React.MouseEvent) => {
    e.stopPropagation()
    let md = `# Conversation: ${s.title}\n`
    md += `*Exported on ${new Date().toLocaleString()}*\n\n---\n\n`

    s.messages.forEach((msg) => {
      const speaker = msg.role === 'user' ? '### 👤 User' : '### 🤖 LocalRAG Assistant'
      md += `${speaker}\n\n${msg.content}\n\n`

      if (msg.activity_log && msg.activity_log.length > 0) {
        md += `*Agent Execution Steps:*\n`
        msg.activity_log.forEach((step, i) => {
          md += `${i + 1}. ${step}\n`
        })
        md += `\n`
      }

      if (msg.citations && msg.citations.length > 0) {
        md += `*Citations:*\n`
        msg.citations.forEach((c) => {
          md += `- ${c}\n`
        })
        md += `\n`
      }

      md += `---\n\n`
    })

    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `${s.title.replace(/[^a-zA-Z0-9_-]/g, '_')}_history.md`
    link.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="flex h-full flex-col bg-white">
      <MainHeader
        title="Conversation History"
        subtitle="Manage, resume, search, and export persistent chat sessions"
      />

      <div className="flex-1 overflow-y-auto p-6">
        <div className="mx-auto max-w-4xl space-y-5">
          {/* Top Bar: Search & Clear */}
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="relative flex-1 max-w-md">
              <Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-[#94A3B8]" />
              <input
                type="text"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Search conversations by title or topic..."
                className="w-full rounded-lg border border-[#E2E6ED] bg-white py-1.5 pl-9 pr-3 text-xs text-[#172033] outline-none placeholder:text-[#94A3B8] focus:border-[#3156A5]"
              />
            </div>

            <div className="flex items-center gap-2">
              <span className="text-xs text-[#94A3B8]">
                {filteredSessions.length} {filteredSessions.length === 1 ? 'thread' : 'threads'}
              </span>
              {sessions.length > 1 && (
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    if (confirm('Clear all conversation history? This cannot be undone.')) {
                      clearAllSessions()
                    }
                  }}
                  className="text-xs text-rose-600 hover:bg-rose-50 hover:text-rose-700"
                >
                  <Trash2 size={13} />
                  <span>Clear All</span>
                </Button>
              )}
            </div>
          </div>

          {/* Session Cards */}
          {filteredSessions.length === 0 ? (
            <EmptyState
              icon={<MessageSquare size={24} />}
              title={searchTerm ? 'No matching conversations' : 'No conversation history yet'}
              description={
                searchTerm
                  ? 'Try searching for another keyword or clear the search query.'
                  : 'Start asking questions in Chat. Your discussions, tool traces, and citations will be saved here automatically.'
              }
            />
          ) : (
            <div className="space-y-3">
              {filteredSessions.map((s) => {
                const isActive = s.id === activeSessionId
                const lastMsg = s.messages[s.messages.length - 1]
                const hasAgentMsg = s.messages.some((m) => m.mode === 'agent')

                return (
                  <div
                    key={s.id}
                    onClick={() => handleOpen(s.id)}
                    className={`group cursor-pointer rounded-xl border p-4 transition-all hover:border-[#CBD5E1] hover:shadow-xs ${
                      isActive ? 'border-[#3156A5]/40 bg-[#F8FAFC]' : 'border-[#E2E6ED] bg-white'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          {editingId === s.id ? (
                            <div
                              className="flex items-center gap-1.5"
                              onClick={(e) => e.stopPropagation()}
                            >
                              <input
                                type="text"
                                value={editTitle}
                                onChange={(e) => setEditTitle(e.target.value)}
                                onKeyDown={(e) => {
                                  if (e.key === 'Enter') handleSaveRename(s.id, e)
                                  if (e.key === 'Escape') setEditingId(null)
                                }}
                                autoFocus
                                className="rounded border border-[#3156A5] px-2 py-0.5 text-xs font-semibold text-[#172033] outline-none"
                              />
                              <button
                                type="button"
                                onClick={(e) => handleSaveRename(s.id, e)}
                                className="text-emerald-600 hover:text-emerald-700"
                              >
                                <Check size={14} />
                              </button>
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation()
                                  setEditingId(null)
                                }}
                                className="text-[#94A3B8] hover:text-[#64748B]"
                              >
                                <X size={14} />
                              </button>
                            </div>
                          ) : (
                            <div className="flex items-center gap-2">
                              <h3 className="truncate text-sm font-semibold text-[#172033]">
                                {s.title}
                              </h3>
                              <button
                                type="button"
                                onClick={(e) => handleStartRename(s, e)}
                                title="Rename conversation"
                                className="opacity-0 transition-opacity hover:text-[#3156A5] group-hover:opacity-100"
                              >
                                <Edit2 size={12} className="text-[#94A3B8]" />
                              </button>
                            </div>
                          )}

                          {isActive && (
                            <span className="rounded-full bg-[#EEF3FC] px-2 py-0.2 text-[10px] font-semibold text-[#3156A5]">
                              Current
                            </span>
                          )}

                          {hasAgentMsg && (
                            <span className="flex items-center gap-1 rounded bg-[#EBF5FB] px-1.5 py-0.2 text-[10px] font-medium text-[#0284C7]">
                              <Sparkles size={10} />
                              <span>Agentic</span>
                            </span>
                          )}
                        </div>

                        {/* Last Message Snippet */}
                        {lastMsg ? (
                          <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-[#64748B]">
                            {lastMsg.content}
                          </p>
                        ) : (
                          <p className="mt-1.5 text-xs text-[#94A3B8] italic">Empty conversation</p>
                        )}

                        <div className="mt-3 flex items-center gap-3 text-[11px] text-[#94A3B8]">
                          <span className="flex items-center gap-1">
                            <Clock size={12} />
                            <span>{formatTimestamp(s.updatedAt)}</span>
                          </span>
                          <span>•</span>
                          <span>
                            {s.messages.length} {s.messages.length === 1 ? 'message' : 'messages'}
                          </span>
                        </div>
                      </div>

                      {/* Action buttons */}
                      <div
                        className="flex items-center gap-1 opacity-80 group-hover:opacity-100"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={(e) => handleExportMarkdown(s, e)}
                          title="Export conversation as Markdown"
                          className="h-8 gap-1 px-2 text-xs text-[#64748B] hover:text-[#172033]"
                        >
                          <Download size={13} />
                          <span className="hidden sm:inline">Export</span>
                        </Button>

                        <Button
                          variant="ghost"
                          size="icon"
                          onClick={(e) => {
                            e.stopPropagation()
                            if (confirm(`Delete conversation "${s.title}"?`)) {
                              deleteSession(s.id)
                            }
                          }}
                          title="Delete conversation"
                          className="h-8 w-8 text-[#94A3B8] hover:text-rose-600"
                        >
                          <Trash2 size={13} />
                        </Button>

                        <Button
                          variant="primary"
                          size="sm"
                          onClick={() => handleOpen(s.id)}
                          className="h-8 gap-1 px-3 text-xs"
                        >
                          <span>Resume</span>
                          <ExternalLink size={12} />
                        </Button>
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
