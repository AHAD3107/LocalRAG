import { useState } from 'react'
import { Paperclip, Send, Square } from 'lucide-react'
import { MainHeader } from '@/components/layout/MainHeader'
import { EmptyState } from '@/components/common/EmptyState'
import { Button } from '@/components/ui/Button'

export function ChatPage() {
  const [message, setMessage] = useState('')

  return (
    <div className="flex h-full flex-col bg-white">
      <MainHeader title="New conversation" subtitle="No document scope selected" />

      <div className="flex-1 overflow-y-auto">
        <EmptyState
          icon={<Send size={20} />}
          title="Start a conversation"
          description="Ask a question about your indexed PDF documents. Answers and citations will appear here."
        />
      </div>

      <div className="border-t border-[#E2E6ED] bg-white px-6 py-4">
        <div className="mx-auto flex max-w-4xl items-end gap-2">
          <Button variant="secondary" size="icon" aria-label="Attach a PDF" title="PDF upload will be available in Phase 2" disabled>
            <Paperclip size={18} />
          </Button>
          <textarea
            value={message}
            onChange={(event) => setMessage(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
              }
            }}
            rows={1}
            placeholder="Ask about your documents..."
            className="max-h-32 min-h-10 flex-1 resize-none rounded-lg border border-[#E2E6ED] bg-white px-3 py-[9px] text-sm text-[#172033] outline-none placeholder:text-[#94A3B8] focus:border-[#3156A5] focus:ring-2 focus:ring-[#3156A5]/10"
          />
          <Button variant="primary" size="icon" aria-label="Send message" disabled={!message.trim()}>
            {message.trim() ? <Send size={18} /> : <Square size={16} />}
          </Button>
        </div>
        <p className="mx-auto mt-2 max-w-4xl text-center text-[11px] text-[#94A3B8]">
          LocalRAG may produce inaccurate answers. Verify important details against the source.
        </p>
      </div>
    </div>
  )
}
