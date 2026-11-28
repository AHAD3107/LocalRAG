import type { PropsWithChildren } from 'react'
import { RetrievalProvider } from '@/context/RetrievalContext'
import { ChatHistoryProvider } from '@/context/ChatHistoryContext'
import { StudyRoomProvider } from '@/context/StudyRoomContext'

export function AppProviders({ children }: PropsWithChildren) {
  return (
    <ChatHistoryProvider>
      <StudyRoomProvider>
        <RetrievalProvider>{children}</RetrievalProvider>
      </StudyRoomProvider>
    </ChatHistoryProvider>
  )
}
