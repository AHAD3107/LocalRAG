import type { PropsWithChildren } from 'react'
import { RetrievalProvider } from '@/context/RetrievalContext'
import { ChatHistoryProvider } from '@/context/ChatHistoryContext'

export function AppProviders({ children }: PropsWithChildren) {
  return (
    <ChatHistoryProvider>
      <RetrievalProvider>{children}</RetrievalProvider>
    </ChatHistoryProvider>
  )
}
