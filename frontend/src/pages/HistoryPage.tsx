import { History } from 'lucide-react'
import { MainHeader } from '@/components/layout/MainHeader'
import { EmptyState } from '@/components/common/EmptyState'

export function HistoryPage() {
  return (
    <div className="flex h-full flex-col bg-white">
      <MainHeader title="Conversation history" subtitle="Stored conversations" />
      <div className="flex-1 overflow-y-auto">
        <EmptyState
          icon={<History size={20} />}
          title="Conversation history is not available yet"
          description="The current backend keeps direct query conversations client-side and has no history-listing endpoint."
        />
      </div>
    </div>
  )
}
