import { useState, useEffect, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Search,
  MessageSquare,
  BookOpen,
  GraduationCap,
  FileText,
  Clock,
  Activity,
  Settings,
  Workflow,
  Plus,
  ArrowRight,
  Layers,
  X,
  FileCheck,
} from 'lucide-react'
import { getDocuments } from '@/lib/api-client'
import { useChatHistory } from '@/context/ChatHistoryContext'
import { useStudyRoom } from '@/context/StudyRoomContext'

interface CommandPaletteProps {
  isOpen: boolean
  onClose: () => void
}

interface CommandItem {
  id: string
  title: string
  subtitle?: string
  category: 'Pages' | 'Study Rooms' | 'Documents' | 'Quick Actions'
  icon: typeof MessageSquare
  action: () => void
  badge?: string
}

export function CommandPalette({ isOpen, onClose }: CommandPaletteProps) {
  const [query, setQuery] = useState('')
  const [selectedIndex, setSelectedIndex] = useState(0)
  const inputRef = useRef<HTMLInputElement>(null)
  const navigate = useNavigate()
  const { createSession } = useChatHistory()
  const { rooms, switchRoom } = useStudyRoom()

  const documents = useQuery({
    queryKey: ['documents'],
    queryFn: getDocuments,
  })

  // Keyboard shortcut Ctrl+K / Cmd+K listener handled in AppShell or globally
  useEffect(() => {
    if (isOpen) {
      setQuery('')
      setSelectedIndex(0)
      setTimeout(() => inputRef.current?.focus(), 50)
    }
  }, [isOpen])

  // Build searchable items
  const items: CommandItem[] = [
    // Pages
    {
      id: 'page-chat',
      title: 'Document Chat',
      subtitle: 'Agentic reasoning & multi-turn questions',
      category: 'Pages',
      icon: MessageSquare,
      action: () => {
        navigate('/')
        onClose()
      },
    },
    {
      id: 'page-study-room',
      title: 'Study Room Workspace',
      subtitle: 'Syllabus, tutor, flowcharts, and exam simulator',
      category: 'Pages',
      icon: BookOpen,
      action: () => {
        navigate('/study-room')
        onClose()
      },
      badge: 'Interactive',
    },
    {
      id: 'page-quiz',
      title: 'Quiz Generator',
      subtitle: 'Autonomous revision quizzes & score tracking',
      category: 'Pages',
      icon: GraduationCap,
      action: () => {
        navigate('/study')
        onClose()
      },
    },
    {
      id: 'page-docs',
      title: 'Document Library',
      subtitle: 'Index, chunk, and manage your PDF files',
      category: 'Pages',
      icon: FileText,
      action: () => {
        navigate('/documents')
        onClose()
      },
    },
    {
      id: 'page-history',
      title: 'Conversation & Quiz History',
      subtitle: 'Review past sessions, tool traces, and quizzes',
      category: 'Pages',
      icon: Clock,
      action: () => {
        navigate('/history')
        onClose()
      },
    },
    {
      id: 'page-system',
      title: 'System & Hardware Monitor',
      subtitle: 'Live CPU, GPU, VRAM, and RAM utilization',
      category: 'Pages',
      icon: Activity,
      action: () => {
        navigate('/system')
        onClose()
      },
    },
    {
      id: 'page-settings',
      title: 'System Settings',
      subtitle: 'Ollama endpoint and backend configuration',
      category: 'Pages',
      icon: Settings,
      action: () => {
        navigate('/settings')
        onClose()
      },
    },

    // Quick Actions
    {
      id: 'action-new-chat',
      title: 'Start New Chat',
      subtitle: 'Reset conversation session with a clean state',
      category: 'Quick Actions',
      icon: Plus,
      action: () => {
        createSession()
        navigate('/')
        onClose()
      },
    },
    {
      id: 'action-flowchart',
      title: 'Open Animated Flowchart',
      subtitle: 'Visualize process flows with glowing particle physics',
      category: 'Quick Actions',
      icon: Workflow,
      action: () => {
        navigate('/study-room')
        onClose()
      },
    },
    {
      id: 'action-exam',
      title: 'Generate Mock Exam Paper',
      subtitle: 'Test university exam readiness with model answers',
      category: 'Quick Actions',
      icon: FileCheck,
      action: () => {
        navigate('/study-room')
        onClose()
      },
    },

    // Study Rooms
    ...rooms.map((room) => ({
      id: `room-${room.id}`,
      title: `${room.name} (${room.code})`,
      subtitle: `${room.materials.length} attached materials • ${room.units.length} syllabus units`,
      category: 'Study Rooms' as const,
      icon: Layers,
      action: () => {
        switchRoom(room.id)
        navigate('/study-room')
        onClose()
      },
    })),

    // Documents
    ...(documents.data || []).map((doc) => ({
      id: `doc-${doc.document_id}`,
      title: doc.filename,
      subtitle: `${doc.chunks} indexed vector passages`,
      category: 'Documents' as const,
      icon: FileText,
      action: () => {
        navigate(`/documents/${doc.document_id}`)
        onClose()
      },
    })),
  ]

  const filteredItems = items.filter(
    (item) =>
      item.title.toLowerCase().includes(query.toLowerCase()) ||
      (item.subtitle && item.subtitle.toLowerCase().includes(query.toLowerCase())) ||
      item.category.toLowerCase().includes(query.toLowerCase()),
  )

  // Keyboard navigation
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (!isOpen) return

      if (e.key === 'ArrowDown') {
        e.preventDefault()
        setSelectedIndex((prev) => (prev < filteredItems.length - 1 ? prev + 1 : 0))
      } else if (e.key === 'ArrowUp') {
        e.preventDefault()
        setSelectedIndex((prev) => (prev > 0 ? prev - 1 : filteredItems.length - 1))
      } else if (e.key === 'Enter') {
        e.preventDefault()
        if (filteredItems[selectedIndex]) {
          filteredItems[selectedIndex].action()
        }
      } else if (e.key === 'Escape') {
        e.preventDefault()
        onClose()
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [isOpen, filteredItems, selectedIndex, onClose])

  if (!isOpen) return null

  // Group by category
  const categories = Array.from(new Set(filteredItems.map((item) => item.category)))

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center bg-slate-900/40 p-4 pt-16 backdrop-blur-sm transition-all sm:pt-24 animate-in fade-in duration-150">
      <div
        className="relative w-full max-w-2xl overflow-hidden rounded-2xl border border-slate-200/80 bg-white/95 shadow-2xl backdrop-blur-md"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Top Search Input */}
        <div className="flex items-center border-b border-[#E2E6ED] px-4 py-3.5">
          <Search size={18} className="text-[#3156A5] mr-3 shrink-0" />
          <input
            ref={inputRef}
            type="text"
            placeholder="Type a command, page, document, or topic... (Esc to close)"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value)
              setSelectedIndex(0)
            }}
            className="flex-1 bg-transparent text-sm font-medium text-[#172033] outline-none placeholder:text-[#94A3B8]"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery('')}
              className="rounded p-1 text-[#94A3B8] hover:text-[#172033]"
            >
              <X size={14} />
            </button>
          )}
          <span className="ml-2 rounded border border-[#E2E6ED] bg-[#F8FAFC] px-1.5 py-0.5 font-mono text-[10px] font-bold text-[#64748B]">
            ESC
          </span>
        </div>

        {/* Results List */}
        <div className="max-h-[380px] overflow-y-auto p-2">
          {filteredItems.length === 0 ? (
            <div className="py-12 text-center text-xs text-[#94A3B8]">
              No commands or documents found matching &ldquo;{query}&rdquo;
            </div>
          ) : (
            categories.map((category) => {
              const categoryItems = filteredItems.filter((i) => i.category === category)
              return (
                <div key={category} className="mb-2">
                  <div className="px-3 py-1 text-[10px] font-bold uppercase tracking-wider text-[#94A3B8]">
                    {category}
                  </div>
                  <div className="space-y-0.5">
                    {categoryItems.map((item) => {
                      const itemIndex = filteredItems.indexOf(item)
                      const isSelected = itemIndex === selectedIndex
                      const Icon = item.icon

                      return (
                        <div
                          key={item.id}
                          onClick={() => item.action()}
                          onMouseEnter={() => setSelectedIndex(itemIndex)}
                          className={`flex items-center justify-between rounded-xl px-3 py-2 cursor-pointer transition-colors ${
                            isSelected
                              ? 'bg-[#EEF3FC] text-[#3156A5]'
                              : 'text-[#334155] hover:bg-[#F8FAFC]'
                          }`}
                        >
                          <div className="flex items-center gap-3 min-w-0">
                            <div
                              className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg ${
                                isSelected ? 'bg-[#3156A5] text-white shadow-xs' : 'bg-[#F1F5F9] text-[#64748B]'
                              }`}
                            >
                              <Icon size={16} />
                            </div>
                            <div className="min-w-0">
                              <p className="truncate text-xs font-semibold">{item.title}</p>
                              {item.subtitle && (
                                <p className="truncate text-[11px] text-[#94A3B8]">{item.subtitle}</p>
                              )}
                            </div>
                          </div>

                          <div className="flex items-center gap-2 shrink-0">
                            {item.badge && (
                              <span className="rounded-full bg-emerald-100 px-2 py-0.5 font-mono text-[9px] font-bold text-emerald-800">
                                {item.badge}
                              </span>
                            )}
                            <ArrowRight
                              size={13}
                              className={isSelected ? 'text-[#3156A5]' : 'text-transparent'}
                            />
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )
            })
          )}
        </div>

        {/* Footer Navigation Hints */}
        <div className="flex items-center justify-between border-t border-[#E2E6ED] bg-[#F8FAFC] px-4 py-2.5 text-[11px] text-[#64748B]">
          <div className="flex items-center gap-3">
            <span className="flex items-center gap-1">
              <kbd className="rounded border border-[#E2E6ED] bg-white px-1.5 py-0.5 font-mono text-[9px] font-bold">
                ↑↓
              </kbd>
              <span>to navigate</span>
            </span>
            <span className="flex items-center gap-1">
              <kbd className="rounded border border-[#E2E6ED] bg-white px-1.5 py-0.5 font-mono text-[9px] font-bold">
                ↵
              </kbd>
              <span>to select</span>
            </span>
            <span className="flex items-center gap-1">
              <kbd className="rounded border border-[#E2E6ED] bg-white px-1.5 py-0.5 font-mono text-[9px] font-bold">
                esc
              </kbd>
              <span>to dismiss</span>
            </span>
          </div>
          <span className="font-mono text-[10px] text-[#3156A5] font-semibold">
            ● 100% Offline Local Engine
          </span>
        </div>
      </div>
    </div>
  )
}
