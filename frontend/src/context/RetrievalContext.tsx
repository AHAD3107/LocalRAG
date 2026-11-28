import { createContext, useContext, useState, type PropsWithChildren } from 'react'

export interface SourceItem {
  filename: string
  page: number
  score: number
  text: string
}

export interface RetrievalEvidence {
  sources: SourceItem[]
  query?: string
  activity_log?: string[]
  step_count?: number
  latency_ms?: number
  citations?: string[]
}

interface RetrievalContextType {
  evidence: RetrievalEvidence | null
  setEvidence: (evidence: RetrievalEvidence | null) => void
}

const RetrievalContext = createContext<RetrievalContextType | undefined>(undefined)

export function RetrievalProvider({ children }: PropsWithChildren) {
  const [evidence, setEvidence] = useState<RetrievalEvidence | null>(null)

  return (
    <RetrievalContext.Provider value={{ evidence, setEvidence }}>
      {children}
    </RetrievalContext.Provider>
  )
}

export function useRetrieval() {
  const context = useContext(RetrievalContext)
  if (!context) {
    throw new Error('useRetrieval must be used within a RetrievalProvider')
  }
  return context
}
