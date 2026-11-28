import { createContext, useContext, useEffect, useState, type PropsWithChildren } from 'react'

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  sources?: Array<{
    filename: string
    page: number
    score: number
    text: string
  }>
  activity_log?: string[]
  citations?: string[]
  step_count?: number
  latency_ms?: number
  mode?: 'rag' | 'agent'
}

export interface ChatSession {
  id: string
  title: string
  createdAt: number
  updatedAt: number
  messages: ChatMessage[]
}

interface ChatHistoryContextType {
  sessions: ChatSession[]
  activeSessionId: string
  activeSession: ChatSession | undefined
  createSession: (initialTitle?: string) => string
  switchSession: (sessionId: string) => void
  updateSessionMessages: (sessionId: string, messages: ChatMessage[]) => void
  renameSession: (sessionId: string, newTitle: string) => void
  deleteSession: (sessionId: string) => void
  clearAllSessions: () => void
}

const STORAGE_KEY = 'localrag_chat_sessions_v1'
const ACTIVE_SESSION_KEY = 'localrag_active_session_id_v1'

const ChatHistoryContext = createContext<ChatHistoryContextType | undefined>(undefined)

function createNewSessionData(title: string = 'New conversation'): ChatSession {
  const now = Date.now()
  return {
    id: `sess_${now}_${Math.random().toString(36).substring(2, 7)}`,
    title,
    createdAt: now,
    updatedAt: now,
    messages: [],
  }
}

export function ChatHistoryProvider({ children }: PropsWithChildren) {
  const [sessions, setSessions] = useState<ChatSession[]>(() => {
    try {
      const stored = localStorage.getItem(STORAGE_KEY)
      if (stored) {
        const parsed = JSON.parse(stored)
        if (Array.isArray(parsed) && parsed.length > 0) {
          return parsed
        }
      }
    } catch {
      // ignore
    }
    return [createNewSessionData()]
  })

  const [activeSessionId, setActiveSessionId] = useState<string>(() => {
    try {
      const storedActive = localStorage.getItem(ACTIVE_SESSION_KEY)
      if (storedActive && sessions.some((s) => s.id === storedActive)) {
        return storedActive
      }
    } catch {
      // ignore
    }
    return sessions[0]?.id || ''
  })

  // Sync sessions to localStorage
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions))
    } catch {
      // ignore
    }
  }, [sessions])

  // Sync activeSessionId to localStorage
  useEffect(() => {
    try {
      if (activeSessionId) {
        localStorage.setItem(ACTIVE_SESSION_KEY, activeSessionId)
      }
    } catch {
      // ignore
    }
  }, [activeSessionId])

  const activeSession = sessions.find((s) => s.id === activeSessionId) || sessions[0]

  const createSession = (initialTitle: string = 'New conversation') => {
    const newSession = createNewSessionData(initialTitle)
    setSessions((prev) => [newSession, ...prev])
    setActiveSessionId(newSession.id)
    return newSession.id
  }

  const switchSession = (sessionId: string) => {
    if (sessions.some((s) => s.id === sessionId)) {
      setActiveSessionId(sessionId)
    }
  }

  const updateSessionMessages = (sessionId: string, messages: ChatMessage[]) => {
    setSessions((prev) =>
      prev.map((s) => {
        if (s.id !== sessionId) return s

        let title = s.title
        // Auto-generate title from the first user question if still default
        if (
          (s.title === 'New conversation' || s.title === 'New chat') &&
          messages.length > 0
        ) {
          const firstUserMsg = messages.find((m) => m.role === 'user')
          if (firstUserMsg && firstUserMsg.content.trim()) {
            const clean = firstUserMsg.content.trim()
            title = clean.length > 40 ? clean.slice(0, 40) + '...' : clean
          }
        }

        return {
          ...s,
          title,
          updatedAt: Date.now(),
          messages,
        }
      }),
    )
  }

  const renameSession = (sessionId: string, newTitle: string) => {
    setSessions((prev) =>
      prev.map((s) => (s.id === sessionId ? { ...s, title: newTitle.trim() || 'Untitled' } : s)),
    )
  }

  const deleteSession = (sessionId: string) => {
    setSessions((prev) => {
      const filtered = prev.filter((s) => s.id !== sessionId)
      if (filtered.length === 0) {
        const fresh = createNewSessionData()
        setActiveSessionId(fresh.id)
        return [fresh]
      }
      if (activeSessionId === sessionId) {
        setActiveSessionId(filtered[0].id)
      }
      return filtered
    })
  }

  const clearAllSessions = () => {
    const fresh = createNewSessionData()
    setSessions([fresh])
    setActiveSessionId(fresh.id)
  }

  return (
    <ChatHistoryContext.Provider
      value={{
        sessions,
        activeSessionId,
        activeSession,
        createSession,
        switchSession,
        updateSessionMessages,
        renameSession,
        deleteSession,
        clearAllSessions,
      }}
    >
      {children}
    </ChatHistoryContext.Provider>
  )
}

export function useChatHistory() {
  const context = useContext(ChatHistoryContext)
  if (!context) {
    throw new Error('useChatHistory must be used within a ChatHistoryProvider')
  }
  return context
}
