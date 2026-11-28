import { useState, useRef, useEffect } from 'react'
import { Send, Square, Bot, User, BookOpen, Loader2, Paperclip, Sparkles, Workflow } from 'lucide-react'
import { useSearchParams } from 'react-router-dom'
import { MainHeader } from '@/components/layout/MainHeader'
import { Button } from '@/components/ui/Button'
import { useRetrieval } from '@/context/RetrievalContext'
import { useChatHistory, type ChatMessage } from '@/context/ChatHistoryContext'

export function ChatPage() {
  const { setEvidence } = useRetrieval()
  const { activeSession, updateSessionMessages, activeSessionId } = useChatHistory()
  const [searchParams, setSearchParams] = useSearchParams()

  const messages: ChatMessage[] = activeSession?.messages || []
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const [interactionMode, setInteractionMode] = useState<'rag' | 'agent'>('agent')
  const fileInputRef = useRef<HTMLInputElement>(null)
  const messagesEndRef = useRef<HTMLDivElement>(null)

  // Handle URL query parameter ?q=... (e.g. from StudyPage "Discuss with Agent")
  useEffect(() => {
    const q = searchParams.get('q')
    if (q) {
      setInput(q)
      setSearchParams({}, { replace: true })
    }
  }, [searchParams, setSearchParams])

  // Automatically sync evidence to InspectorPanel when session opens or switches
  useEffect(() => {
    if (messages.length > 0) {
      const lastWithEvidence = [...messages].reverse().find(
        (m) =>
          m.role === 'assistant' &&
          ((m.sources && m.sources.length > 0) || (m.activity_log && m.activity_log.length > 0))
      )
      if (lastWithEvidence) {
        setEvidence({
          sources: lastWithEvidence.sources || [],
          query: '',
          activity_log: lastWithEvidence.activity_log,
          citations: lastWithEvidence.citations,
          step_count: lastWithEvidence.step_count,
          latency_ms: lastWithEvidence.latency_ms,
        })
      }
    }
  }, [activeSessionId])

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages, isLoading, isUploading])

  const setMessages = (updater: (prev: ChatMessage[]) => ChatMessage[]) => {
    const updated = updater(messages)
    updateSessionMessages(activeSessionId, updated)
  }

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

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: question,
    }

    const nextMessages = [...messages, userMessage]
    setMessages(() => nextMessages)
    setInput('')
    setIsLoading(true)

    const endpoint = interactionMode === 'agent' ? '/api/agent' : '/api/query'

    try {
      const response = await fetch(endpoint, {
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
      const assistantMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: data.answer || 'No response returned from the server.',
        sources: data.sources || [],
        activity_log: data.activity_log || [],
        citations: data.citations || [],
        step_count: data.step_count || 0,
        latency_ms: data.total_latency_ms || 0,
        mode: interactionMode,
      }

      setMessages(() => [...nextMessages, assistantMessage])
      setEvidence({
        sources: data.sources || [],
        query: question,
        activity_log: data.activity_log || [],
        citations: data.citations || [],
        step_count: data.step_count || 0,
        latency_ms: data.total_latency_ms || 0,
      })
    } catch (error) {
      const errorMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: `Error: Unable to get an answer. Please make sure the FastAPI backend and Ollama are running. (${error instanceof Error ? error.message : String(error)})`,
      }
      setMessages(() => [...nextMessages, errorMessage])
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <div className="flex h-full flex-col bg-white">
      <MainHeader
        title={activeSession?.title || 'Document Chat'}
        subtitle={
          interactionMode === 'agent'
            ? 'Agentic AI Mode • Autonomous Reasoning & Verified Citations'
            : 'Direct RAG Mode • Fast Semantic Search'
        }
      />

      <div className="flex-1 overflow-y-auto p-6">
        {messages.length === 0 ? (
          <div className="mx-auto max-w-2xl py-12 text-center">
            <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-tr from-[#3156A5] to-[#4F46E5] text-white shadow-lg shadow-blue-500/20">
              <Sparkles size={24} />
            </div>
            <h2 className="mt-4 text-lg font-bold text-[#172033]">
              Ask LocalRAG Anything About Your Course
            </h2>
            <p className="mx-auto mt-1 max-w-md text-xs leading-relaxed text-[#64748B]">
              100% offline, private neural search and multi-step reasoning across your indexed PDF collection.
            </p>

            <div className="mt-6 grid grid-cols-1 gap-2.5 sm:grid-cols-3 text-left">
              {[
                {
                  icon: '🔍',
                  title: 'Comparative Analysis',
                  prompt: 'Compare Unit 1 and Unit 2: how does Unit 1 establish environmental protection and how does Unit 2 turn that into an assessment?',
                },
                {
                  icon: '📋',
                  title: 'Process Lifecycle',
                  prompt: 'What are the 7 sequential stages of an Environmental Impact Assessment (EIA)?',
                },
                {
                  icon: '⚖️',
                  title: 'Screening & Mitigation',
                  prompt: 'Explain the difference between EIA screening and scoping, with examples.',
                },
              ].map((card, i) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => setInput(card.prompt)}
                  className="flex flex-col justify-between rounded-xl border border-[#E2E6ED] bg-white p-3.5 shadow-2xs transition-all hover:border-[#3156A5] hover:shadow-xs group cursor-pointer"
                >
                  <span className="text-lg">{card.icon}</span>
                  <span className="mt-2 text-xs font-bold text-[#172033] group-hover:text-[#3156A5]">
                    {card.title}
                  </span>
                  <p className="mt-1 line-clamp-2 text-[11px] leading-relaxed text-[#64748B]">
                    &ldquo;{card.prompt}&rdquo;
                  </p>
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="mx-auto flex max-w-4xl flex-col gap-6">
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex gap-3 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                {msg.role === 'assistant' && (
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#EAEFF9] text-[#3156A5]">
                    {msg.mode === 'agent' ? <Sparkles size={18} /> : <Bot size={18} />}
                  </div>
                )}
                <div
                  className={`max-w-[85%] rounded-xl px-4 py-3 text-sm leading-relaxed ${
                    msg.role === 'user'
                      ? 'bg-[#3156A5] text-white'
                      : 'border border-[#E2E6ED] bg-white text-[#172033] shadow-xs'
                  }`}
                >
                  {/* Agent Execution Trace */}
                  {msg.activity_log && msg.activity_log.length > 0 && (
                    <div className="mb-3 rounded-lg border border-[#E2E6ED] bg-[#F8FAFC] p-2.5 text-xs">
                      <div className="flex items-center justify-between font-medium text-[#172033]">
                        <div className="flex items-center gap-1.5 text-[#3156A5]">
                          <Workflow size={13} />
                          <span className="font-semibold">Agent Reasoning & Tool Execution</span>
                        </div>
                        {msg.step_count ? (
                          <span className="rounded border border-[#E2E6ED] bg-white px-1.5 py-0.5 font-mono text-[10px] text-[#64748B]">
                            {msg.step_count} step{msg.step_count > 1 ? 's' : ''}
                          </span>
                        ) : null}
                      </div>
                      <div className="mt-2 space-y-1">
                        {msg.activity_log.map((act, i) => (
                          <div key={i} className="flex items-center gap-2 text-[11px] text-[#475569]">
                            <span className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-[#EEF3FC] font-mono text-[9px] font-bold text-[#3156A5]">
                              {i + 1}
                            </span>
                            <span>{act}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="whitespace-pre-wrap">{msg.content}</div>

                  {/* Citations and sources */}
                  {((msg.sources && msg.sources.length > 0) || (msg.citations && msg.citations.length > 0)) && (
                    <div className="mt-3 border-t border-[#E2E6ED] pt-3 text-xs text-[#64748B]">
                      <div className="flex items-center justify-between font-medium text-[#475569]">
                        <div className="flex items-center gap-1.5">
                          <BookOpen size={14} />
                          <span>Sources & Citations:</span>
                        </div>
                        {((msg.sources && msg.sources.length > 0) || (msg.activity_log && msg.activity_log.length > 0)) && (
                          <button
                            type="button"
                            onClick={() =>
                              setEvidence({
                                sources: msg.sources || [],
                                query: '',
                                activity_log: msg.activity_log,
                                citations: msg.citations,
                                step_count: msg.step_count,
                                latency_ms: msg.latency_ms,
                              })
                            }
                            className="text-[11px] font-medium text-[#3156A5] hover:underline cursor-pointer"
                          >
                            Inspect Sources & Trace →
                          </button>
                        )}
                      </div>
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        {msg.sources && msg.sources.length > 0
                          ? msg.sources.map((src, idx) => (
                              <button
                                key={idx}
                                type="button"
                                onClick={() =>
                                  setEvidence({
                                    sources: msg.sources || [],
                                    query: '',
                                    activity_log: msg.activity_log,
                                    citations: msg.citations,
                                    step_count: msg.step_count,
                                    latency_ms: msg.latency_ms,
                                  })
                                }
                                title="Click to view details in inspector"
                                className="inline-flex items-center rounded-md border border-[#CBD5E1] bg-[#F8FAFC] px-2 py-0.5 font-mono text-[11px] text-[#334155] transition-colors hover:border-[#3156A5] hover:bg-[#EEF3FC] hover:text-[#3156A5]"
                              >
                                {src.filename} (p. {src.page})
                              </button>
                            ))
                          : msg.citations?.map((c, idx) => (
                              <span
                                key={idx}
                                className="inline-flex items-center rounded-md border border-[#CBD5E1] bg-[#F8FAFC] px-2 py-0.5 font-mono text-[11px] text-[#334155]"
                              >
                                {c}
                              </span>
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
                  {interactionMode === 'agent' ? <Sparkles size={18} /> : <Bot size={18} />}
                </div>
                <div className="flex items-center gap-2 rounded-xl border border-[#E2E6ED] bg-white px-4 py-3 text-sm text-[#64748B]">
                  <Loader2 size={16} className="animate-spin text-[#3156A5]" />
                  <span>
                    {isUploading
                      ? 'Uploading and indexing PDF...'
                      : interactionMode === 'agent'
                      ? 'Agent is analyzing request, selecting tools, and reasoning...'
                      : 'Searching documents and generating response...'}
                  </span>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      <div className="border-t border-[#E2E6ED] bg-white px-6 py-3">
        {/* Interaction Mode Selector */}
        <div className="mx-auto flex max-w-4xl items-center justify-between pb-2 text-xs">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-[#172033]">Mode:</span>
            <div className="flex items-center rounded-lg border border-[#E2E6ED] bg-[#F7F8FA] p-0.5">
              <button
                type="button"
                onClick={() => setInteractionMode('agent')}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1 font-medium transition-colors ${
                  interactionMode === 'agent'
                    ? 'bg-[#3156A5] text-white shadow-xs'
                    : 'text-[#64748B] hover:text-[#172033]'
                }`}
              >
                <Sparkles size={13} />
                <span>Agentic AI (Multi-Step Reasoning)</span>
              </button>
              <button
                type="button"
                onClick={() => setInteractionMode('rag')}
                className={`rounded-md px-3 py-1 font-medium transition-colors ${
                  interactionMode === 'rag'
                    ? 'bg-white text-[#3156A5] shadow-xs'
                    : 'text-[#64748B] hover:text-[#172033]'
                }`}
              >
                Direct RAG
              </button>
            </div>
          </div>
          <span className="text-[11px] text-[#94A3B8]">
            {interactionMode === 'agent'
              ? 'Autonomous tool selection, multi-doc reasoning & citations'
              : 'Direct single-turn similarity lookup'}
          </span>
        </div>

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
            placeholder={
              interactionMode === 'agent'
                ? 'Ask the Agent anything (e.g. Compare Unit 1 & Unit 2, summarize, or ask deep questions)...'
                : 'Ask a question about your documents... (Press Enter to send)'
            }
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
          LocalRAG runs 100% offline using your local documents and hardware. Press Enter to send, Shift+Enter for newline.
        </p>
      </div>
    </div>
  )
}
