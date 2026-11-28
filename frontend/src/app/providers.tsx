import type { PropsWithChildren } from 'react'
import { RetrievalProvider } from '@/context/RetrievalContext'

export function AppProviders({ children }: PropsWithChildren) {
  return <RetrievalProvider>{children}</RetrievalProvider>
}
