import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  GraduationCap,
  Sparkles,
  Eye,
  EyeOff,
  Copy,
  Check,
  BookOpen,
  MessageSquare,
  Loader2,
  SlidersHorizontal,
} from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { getDocuments } from '@/lib/api-client'
import { MainHeader } from '@/components/layout/MainHeader'
import { EmptyState } from '@/components/common/EmptyState'
import { Button } from '@/components/ui/Button'

interface StudyQuestionItem {
  id: number
  question: string
  question_type: string
  source: string
  hint_or_answer: string
}

interface StudyResponse {
  topic: string
  target_document: string
  difficulty: string
  question_count: number
  raw_content: string
  questions: StudyQuestionItem[]
  supporting_citations: string[]
}

export function StudyPage() {
  const navigate = useNavigate()
  const [selectedDoc, setSelectedDoc] = useState('all')
  const [topic, setTopic] = useState('')
  const [difficulty, setDifficulty] = useState('conceptual')
  const [questionCount, setQuestionCount] = useState(5)
  const [isLoading, setIsLoading] = useState(false)
  const [studyData, setStudyData] = useState<StudyResponse | null>(null)
  const [revealed, setRevealed] = useState<Record<number, boolean>>({})
  const [copied, setCopied] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  const documents = useQuery({
    queryKey: ['documents'],
    queryFn: getDocuments,
  })

  const handleGenerate = async () => {
    setIsLoading(true)
    setErrorMsg(null)
    setRevealed({})

    try {
      const response = await fetch('/api/study/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          document_id: selectedDoc === 'all' ? null : selectedDoc,
          topic: topic.trim() || null,
          difficulty,
          count: questionCount,
        }),
      })

      if (!response.ok) {
        const err = await response.json().catch(() => ({}))
        throw new Error(err.detail || `Server returned status ${response.status}`)
      }

      const data: StudyResponse = await response.json()
      setStudyData(data)
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err))
    } finally {
      setIsLoading(false)
    }
  }

  const toggleReveal = (id: number) => {
    setRevealed((prev) => ({ ...prev, [id]: !prev[id] }))
  }

  const handleCopyMarkdown = async () => {
    if (!studyData) return
    let md = `# Study Quiz: ${studyData.topic}\n`
    md += `Document Scope: ${studyData.target_document} | Difficulty: ${studyData.difficulty}\n\n`
    studyData.questions.forEach((q, i) => {
      md += `### ${i + 1}. [${q.question_type}] ${q.question}\n`
      if (q.source) md += `*Source: ${q.source}*\n`
      if (q.hint_or_answer) md += `**Answer / Key:** ${q.hint_or_answer}\n\n`
    })
    try {
      await navigator.clipboard.writeText(md)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch {
      // ignore
    }
  }

  const askAgent = (question: string) => {
    navigate(`/?q=${encodeURIComponent(question)}`)
  }

  return (
    <div className="flex h-full flex-col bg-white">
      <MainHeader
        title="Study & Quiz Assistant"
        subtitle="Autonomous agent-generated conceptual questions, revision flashcards, and grounded answer keys"
      />

      <div className="flex-1 overflow-y-auto p-6">
        <div className="mx-auto max-w-4xl space-y-6">
          {/* Controls Card */}
          <div className="rounded-xl border border-[#E2E6ED] bg-white p-5 shadow-xs">
            <div className="mb-4 flex items-center justify-between border-b border-[#F1F5F9] pb-3">
              <div className="flex items-center gap-2">
                <SlidersHorizontal size={16} className="text-[#3156A5]" />
                <h2 className="text-sm font-semibold text-[#172033]">Quiz Configuration</h2>
              </div>
              <span className="text-xs text-[#94A3B8]">Powered by LocalRAG Agent</span>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {/* Document selection */}
              <div>
                <label className="mb-1 block text-xs font-medium text-[#475569]">
                  Target Document
                </label>
                <select
                  value={selectedDoc}
                  onChange={(e) => setSelectedDoc(e.target.value)}
                  disabled={isLoading}
                  className="w-full rounded-lg border border-[#E2E6ED] bg-white px-2.5 py-1.5 text-xs text-[#172033] outline-none focus:border-[#3156A5]"
                >
                  <option value="all">All Indexed Documents</option>
                  {documents.data?.map((d) => (
                    <option key={d.document_id} value={d.document_id}>
                      {d.filename}
                    </option>
                  ))}
                </select>
              </div>

              {/* Difficulty */}
              <div>
                <label className="mb-1 block text-xs font-medium text-[#475569]">
                  Difficulty Level
                </label>
                <select
                  value={difficulty}
                  onChange={(e) => setDifficulty(e.target.value)}
                  disabled={isLoading}
                  className="w-full rounded-lg border border-[#E2E6ED] bg-white px-2.5 py-1.5 text-xs text-[#172033] outline-none focus:border-[#3156A5]"
                >
                  <option value="conceptual">Conceptual & Analytical</option>
                  <option value="difficult">Challenging / Deep</option>
                  <option value="basic">Factual & Definitions</option>
                  <option value="mixed">Mixed Comprehensive</option>
                </select>
              </div>

              {/* Question Count */}
              <div>
                <label className="mb-1 block text-xs font-medium text-[#475569]">
                  Question Count
                </label>
                <select
                  value={questionCount}
                  onChange={(e) => setQuestionCount(Number(e.target.value))}
                  disabled={isLoading}
                  className="w-full rounded-lg border border-[#E2E6ED] bg-white px-2.5 py-1.5 text-xs text-[#172033] outline-none focus:border-[#3156A5]"
                >
                  <option value={3}>3 Questions (Quick check)</option>
                  <option value={5}>5 Questions (Standard)</option>
                  <option value={10}>10 Questions (Deep quiz)</option>
                </select>
              </div>

              {/* Topic */}
              <div>
                <label className="mb-1 block text-xs font-medium text-[#475569]">
                  Specific Topic (Optional)
                </label>
                <input
                  type="text"
                  placeholder="e.g. EIA steps, Screening..."
                  value={topic}
                  onChange={(e) => setTopic(e.target.value)}
                  disabled={isLoading}
                  className="w-full rounded-lg border border-[#E2E6ED] bg-white px-2.5 py-1.5 text-xs text-[#172033] outline-none focus:border-[#3156A5] placeholder:text-[#94A3B8]"
                />
              </div>
            </div>

            <div className="mt-4 flex items-center justify-between border-t border-[#F1F5F9] pt-4">
              <p className="text-[11px] text-[#94A3B8]">
                Agent examines your local PDFs, retrieves key passages, and formulates concept test questions.
              </p>
              <Button
                variant="primary"
                onClick={handleGenerate}
                disabled={isLoading}
                className="gap-2"
              >
                {isLoading ? (
                  <>
                    <Loader2 size={16} className="animate-spin" />
                    <span>Synthesizing Quiz...</span>
                  </>
                ) : (
                  <>
                    <Sparkles size={16} />
                    <span>Generate Quiz</span>
                  </>
                )}
              </Button>
            </div>
          </div>

          {/* Error Message */}
          {errorMsg && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-700">
              {errorMsg}
            </div>
          )}

          {/* Loading State */}
          {isLoading && (
            <div className="rounded-xl border border-[#E2E6ED] bg-white p-12 text-center shadow-xs">
              <Loader2 size={32} className="mx-auto animate-spin text-[#3156A5]" />
              <h3 className="mt-4 text-sm font-semibold text-[#172033]">
                Agent is Reading Documents & Formulating Quiz
              </h3>
              <p className="mx-auto mt-1 max-w-md text-xs leading-5 text-[#64748B]">
                Performing hybrid semantic retrieval, extracting technical definitions, and generating rigorous concept-checking questions with answer keys.
              </p>
            </div>
          )}

          {/* Quiz Results */}
          {!isLoading && studyData && (
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded-md bg-[#EEF3FC] px-2.5 py-1 text-xs font-semibold text-[#3156A5]">
                    {studyData.topic}
                  </span>
                  <span className="rounded-md bg-[#F1F5F9] px-2.5 py-1 text-xs font-medium text-[#475569]">
                    {studyData.questions.length || studyData.question_count} Questions
                  </span>
                  <span className="rounded-md bg-[#EBF5FB] px-2.5 py-1 text-xs font-medium text-[#0284C7] capitalize">
                    {studyData.difficulty}
                  </span>
                </div>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={handleCopyMarkdown}
                  className="gap-1.5 text-xs"
                >
                  {copied ? <Check size={14} className="text-emerald-600" /> : <Copy size={14} />}
                  <span>{copied ? 'Copied Markdown' : 'Copy Quiz'}</span>
                </Button>
              </div>

              {/* Render Question Cards */}
              {studyData.questions.length > 0 ? (
                <div className="space-y-4">
                  {studyData.questions.map((q, idx) => {
                    const isRevealed = !!revealed[q.id || idx]
                    return (
                      <div
                        key={idx}
                        className="rounded-xl border border-[#E2E6ED] bg-white p-5 shadow-xs transition-shadow hover:border-[#CBD5E1]"
                      >
                        <div className="flex items-start justify-between gap-3">
                          <div className="flex items-center gap-2">
                            <span className="flex h-6 w-6 items-center justify-center rounded-full bg-[#3156A5] text-xs font-bold text-white">
                              {idx + 1}
                            </span>
                            <span className="rounded bg-[#F1F5F9] px-2 py-0.5 text-[11px] font-semibold text-[#475569]">
                              {q.question_type || 'Conceptual'}
                            </span>
                          </div>
                          {q.source && (
                            <span className="rounded border border-[#CBD5E1] bg-[#F8FAFC] px-2 py-0.5 font-mono text-[10px] text-[#475569]">
                              {q.source}
                            </span>
                          )}
                        </div>

                        <p className="mt-3 text-sm font-medium leading-relaxed text-[#172033]">
                          {q.question}
                        </p>

                        {/* Expandable Answer Section */}
                        {isRevealed && (
                          <div className="mt-4 rounded-lg border border-emerald-200 bg-emerald-50/70 p-3.5 text-xs text-[#065F46]">
                            <p className="font-semibold text-emerald-900">Answer Key & Evidence Guidance:</p>
                            <p className="mt-1 leading-relaxed text-[#047857]">
                              {q.hint_or_answer || 'Refer to the supporting document pages for the detailed proof.'}
                            </p>
                          </div>
                        )}

                        <div className="mt-4 flex items-center justify-between border-t border-[#F1F5F9] pt-3">
                          <button
                            type="button"
                            onClick={() => toggleReveal(q.id || idx)}
                            className="inline-flex items-center gap-1.5 text-xs font-medium text-[#3156A5] transition-colors hover:text-[#1E3A8A]"
                          >
                            {isRevealed ? <EyeOff size={14} /> : <Eye size={14} />}
                            <span>{isRevealed ? 'Hide Answer' : 'Reveal Answer Key'}</span>
                          </button>

                          <button
                            type="button"
                            onClick={() => askAgent(`Explain this question in detail: ${q.question}`)}
                            className="inline-flex items-center gap-1.5 text-xs font-medium text-[#64748B] transition-colors hover:text-[#172033]"
                          >
                            <MessageSquare size={13} />
                            <span>Discuss with Agent</span>
                          </button>
                        </div>
                      </div>
                    )
                  })}
                </div>
              ) : (
                <div className="rounded-xl border border-[#E2E6ED] bg-white p-5">
                  <div className="whitespace-pre-wrap font-sans text-sm leading-relaxed text-[#172033]">
                    {studyData.raw_content}
                  </div>
                </div>
              )}

              {/* Citations Footer */}
              {studyData.supporting_citations.length > 0 && (
                <div className="rounded-xl border border-[#E2E6ED] bg-[#F8FAFC] p-4 text-xs text-[#64748B]">
                  <div className="flex items-center gap-1.5 font-medium text-[#475569]">
                    <BookOpen size={14} />
                    <span>Supporting Document References:</span>
                  </div>
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {studyData.supporting_citations.map((c, i) => (
                      <span
                        key={i}
                        className="rounded border border-[#CBD5E1] bg-white px-2 py-0.5 font-mono text-[11px] text-[#334155]"
                      >
                        {c}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Initial Empty State */}
          {!isLoading && !studyData && (
            <EmptyState
              icon={<GraduationCap size={24} />}
              title="Ready to Test Your Understanding"
              description="Select a document or topic above and click 'Generate Quiz'. The Agent will formulate concept questions, answer guidance, and exact citation references."
            />
          )}
        </div>
      </div>
    </div>
  )
}
