import { useState, useRef, useEffect } from 'react'
import { Send, Square, Bot, User, BookOpen, Loader2, Paperclip } from 'lucide-react'
import { MainHeader } from '@/components/layout/MainHeader'
import { EmptyState } from '@/components/common/EmptyState'
import { Button } from '@/components/ui/Button'
import { useRetrieval } from '@/context/RetrievalContext'

interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  sources?: Array<{
    filename: string
    page: number
    score: number
    text: string
  }>
}

export function ChatPage() {
  const { setEvidence } = useRetrieval()
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const messagesEndRef = useRef<HTMLDivElement>(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages, isLoading, isUploading])

  const handleFileUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (!file) return

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      alert('Please upload a PDF file.')
      return
    }

    setIsUploading(true)
    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}))
        throw new Error(errorData.detail || `Upload failed with status ${response.status}`)
      }

      const data = await response.json()
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content: `✅ Successfully uploaded and indexed **${data.filename}** (${data.chunks} chunks created). You can now ask questions about it!`,
        },
      ])
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content: `❌ Upload failed: ${error instanceof Error ? error.message : String(error)}`,
        },
      ])
    } finally {
      setIsUploading(false)
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  const handleSend = async () => {
    const question = input.trim()
    if (!question || isLoading) return

    const userMessage: Message = {
      id: crypto.randomUUID(),
      role: 'user',
      content: question,
    }

    setMessages((prev) => [...prev, userMessage])
    setInput('')
    setIsLoading(true)

    try {
      const response = await fetch('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
        }),
      })

      if (!response.ok) {
        throw new Error(`Request failed with status ${response.status}`)
      }

      const data = await response.json()
      const assistantMessage: Message = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: data.answer || 'No response returned from the server.',
        sources: data.sources || [],
      }

      setMessages((prev) => [...prev, assistantMessage])
      setEvidence({
        sources: data.sources || [],
        query: question,
      })
    } catch (error) {
      const errorMessage: Message = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: `Error: Unable to get an answer. Please make sure the FastAPI backend and Ollama are running. (${error instanceof Error ? error.message : String(error)})`,
      }
      setMessages((prev) => [...prev, errorMessage])
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <div className="flex h-full flex-col bg-white">
      <MainHeader title="Document Chat" subtitle="Ask questions across your indexed PDF collection" />

      <div className="flex-1 overflow-y-auto p-6">
        {messages.length === 0 ? (
          <EmptyState
            icon={<Send size={20} />}
            title="Start a conversation"
            description="Ask a question about your indexed PDF documents. Answers and citations will appear here."
          />
        ) : (
          <div className="mx-auto flex max-w-4xl flex-col gap-6">
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex gap-3 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                {msg.role === 'assistant' && (
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#EAEFF9] text-[#3156A5]">
                    <Bot size={18} />
                  </div>
                )}
                <div
                  className={`max-w-[85%] rounded-xl px-4 py-3 text-sm leading-relaxed ${
                    msg.role === 'user'
                      ? 'bg-[#3156A5] text-white'
                      : 'border border-[#E2E6ED] bg-white text-[#172033] shadow-xs'
                  }`}
                >
                  <div className="whitespace-pre-wrap">{msg.content}</div>

                  {msg.sources && msg.sources.length > 0 && (
                    <div className="mt-3 border-t border-[#E2E6ED] pt-3 text-xs text-[#64748B]">
                      <div className="flex items-center gap-1.5 font-medium text-[#475569]">
                        <BookOpen size={14} />
                        <span>Sources & Citations:</span>
                      </div>
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        {msg.sources.map((src, idx) => (
                          <button
                            key={idx}
                            type="button"
                            onClick={() => setEvidence({ sources: msg.sources || [], query: '' })}
                            title="Click to view details in inspector"
                            className="inline-flex items-center rounded-md border border-[#CBD5E1] bg-[#F8FAFC] px-2 py-0.5 font-mono text-[11px] text-[#334155] transition-colors hover:border-[#3156A5] hover:bg-[#EEF3FC] hover:text-[#3156A5]"
                          >
                            {src.filename} (p. {src.page})
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
                {msg.role === 'user' && (
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#3156A5] text-white">
                    <User size={18} />
                  </div>
                )}
              </div>
            ))}

            {(isLoading || isUploading) && (
              <div className="flex items-center gap-3">
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#EAEFF9] text-[#3156A5]">
                  <Bot size={18} />
                </div>
                <div className="flex items-center gap-2 rounded-xl border border-[#E2E6ED] bg-white px-4 py-3 text-sm text-[#64748B]">
                  <Loader2 size={16} className="animate-spin text-[#3156A5]" />
                  <span>
                    {isUploading ? 'Uploading and indexing PDF...' : 'Searching documents and generating response...'}
                  </span>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      <div className="border-t border-[#E2E6ED] bg-white px-6 py-4">
        <div className="mx-auto flex max-w-4xl items-end gap-2">
          <input
            type="file"
            ref={fileInputRef}
            onChange={handleFileUpload}
            accept=".pdf"
            className="hidden"
          />
          <Button
            variant="secondary"
            size="icon"
            aria-label="Upload PDF"
            title="Upload a new PDF to your library"
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading || isLoading}
          >
            {isUploading ? <Loader2 size={18} className="animate-spin" /> : <Paperclip size={18} />}
          </Button>
          <textarea
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                handleSend()
              }
            }}
            rows={1}
            placeholder="Ask a question about your documents... (Press Enter to send)"
            disabled={isLoading || isUploading}
            className="max-h-32 min-h-10 flex-1 resize-none rounded-lg border border-[#E2E6ED] bg-white px-3 py-[9px] text-sm text-[#172033] outline-none placeholder:text-[#94A3B8] focus:border-[#3156A5] focus:ring-2 focus:ring-[#3156A5]/10 disabled:opacity-50"
          />
          <Button
            variant="primary"
            size="icon"
            aria-label="Send message"
            onClick={handleSend}
            disabled={!input.trim() || isLoading || isUploading}
          >
            {isLoading ? <Square size={16} /> : <Send size={18} />}
          </Button>
        </div>
        <p className="mx-auto mt-2 max-w-4xl text-center text-[11px] text-[#94A3B8]">
          LocalRAG answers strictly using your local documents. Press Enter to send, Shift+Enter for newline.
        </p>
      </div>
    </div>
  )
}
