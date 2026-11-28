import { useState, useEffect } from 'react'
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
  Clock,
  History,
  Trash2,
  ExternalLink,
} from 'lucide-react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { getDocuments } from '@/lib/api-client'
import { MainHeader } from '@/components/layout/MainHeader'
import { EmptyState } from '@/components/common/EmptyState'
import { Button } from '@/components/ui/Button'
import {
  getSavedQuizzes,
  saveQuiz,
  deleteSavedQuiz,
  type SavedQuiz,
} from '@/lib/quiz-storage'

function formatTimestamp(ts: number) {
  const diffSec = Math.floor((Date.now() - ts) / 1000)
  if (diffSec < 60) return 'Just now'
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`
  return new Date(ts).toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function StudyPage() {
  const navigate = useNavigate()
  const [searchParams] = useSearchParams()

  const [activeTab, setActiveTab] = useState<'generate' | 'history'>('generate')
  const [selectedDoc, setSelectedDoc] = useState('all')
  const [topic, setTopic] = useState('')
  const [difficulty, setDifficulty] = useState('conceptual')
  const [questionCount, setQuestionCount] = useState(5)
  const [isLoading, setIsLoading] = useState(false)
  const [activeQuiz, setActiveQuiz] = useState<SavedQuiz | null>(null)
  const [savedQuizzes, setSavedQuizzes] = useState<SavedQuiz[]>(() => getSavedQuizzes())
  const [revealed, setRevealed] = useState<Record<number, boolean>>({})
  const [copied, setCopied] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  const documents = useQuery({
    queryKey: ['documents'],
    queryFn: getDocuments,
  })

  // Load quiz from URL ?quiz_id=... if present
  useEffect(() => {
    const qid = searchParams.get('quiz_id')
    if (qid) {
      const match = savedQuizzes.find((q) => q.id === qid)
      if (match) {
        setActiveQuiz(match)
        setActiveTab('generate')
      }
    }
  }, [searchParams, savedQuizzes])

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

      const data = await response.json()
      const newSaved = saveQuiz({
        title: data.topic || 'Concept Study Quiz',
        topic: data.topic || topic.trim() || 'Concept Study',
        target_document: data.target_document || (selectedDoc === 'all' ? 'All Documents' : selectedDoc),
        difficulty: data.difficulty || difficulty,
        question_count: data.questions?.length || data.question_count || questionCount,
        questions: data.questions || [],
        supporting_citations: data.supporting_citations || [],
        raw_content: data.raw_content || '',
      })

      setSavedQuizzes(getSavedQuizzes())
      setActiveQuiz(newSaved)
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err))
    } finally {
      setIsLoading(false)
    }
  }

  const toggleReveal = (id: number) => {
    setRevealed((prev) => ({ ...prev, [id]: !prev[id] }))
  }

  const handleDeleteQuiz = (id: string, e?: React.MouseEvent) => {
    e?.stopPropagation()
    const updated = deleteSavedQuiz(id)
    setSavedQuizzes(updated)
    if (activeQuiz?.id === id) {
      setActiveQuiz(null)
    }
  }

  const handleCopyMarkdown = async (quiz: SavedQuiz) => {
    let md = `# Study Quiz: ${quiz.title || quiz.topic}\n`
    md += `Scope: ${quiz.target_document} | Difficulty: ${quiz.difficulty} | Questions: ${quiz.questions.length}\n\n---\n\n`
    if (quiz.questions.length > 0) {
      quiz.questions.forEach((q, i) => {
        md += `### ${i + 1}. [${q.question_type || 'Conceptual'}] ${q.question}\n`
        if (q.source) md += `*Source: ${q.source}*\n`
        if (q.hint_or_answer) md += `**Answer Key:** ${q.hint_or_answer}\n\n`
      })
    } else if (quiz.raw_content) {
      md += quiz.raw_content + '\n'
    }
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
        subtitle="Agent-generated revision quizzes, concept checks, and persistent quiz history"
      />

      {/* Subheader Navigation: Generator vs History */}
      <div className="flex items-center gap-2 border-b border-[#E2E6ED] px-6 py-2.5">
        <button
          type="button"
          onClick={() => setActiveTab('generate')}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
            activeTab === 'generate'
              ? 'bg-[#EEF3FC] text-[#3156A5]'
              : 'text-[#64748B] hover:bg-[#F7F8FA] hover:text-[#172033]'
          }`}
        >
          <Sparkles size={14} />
          <span>Active Quiz & Generator</span>
        </button>

        <button
          type="button"
          onClick={() => setActiveTab('history')}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
            activeTab === 'history'
              ? 'bg-[#EEF3FC] text-[#3156A5]'
              : 'text-[#64748B] hover:bg-[#F7F8FA] hover:text-[#172033]'
          }`}
        >
          <History size={14} />
          <span>Quiz History & Flashcards</span>
          {savedQuizzes.length > 0 && (
            <span
              className={`rounded-full px-1.5 py-0.2 text-[10px] ${
                activeTab === 'history' ? 'bg-[#3156A5] text-white' : 'bg-[#E2E6ED] text-[#64748B]'
              }`}
            >
              {savedQuizzes.length}
            </span>
          )}
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-6">
        <div className="mx-auto max-w-4xl space-y-6">
          {/* TAB 1: GENERATE / VIEW ACTIVE QUIZ */}
          {activeTab === 'generate' && (
            <>
              {/* Quiz Configuration Panel */}
              <div className="rounded-xl border border-[#E2E6ED] bg-white p-5 shadow-xs">
                <div className="mb-4 flex items-center justify-between border-b border-[#F1F5F9] pb-3">
                  <div className="flex items-center gap-2">
                    <SlidersHorizontal size={16} className="text-[#3156A5]" />
                    <h2 className="text-sm font-semibold text-[#172033]">Configure New Quiz</h2>
                  </div>
                  <span className="text-xs text-[#94A3B8]">Autonomous Agent Formulation</span>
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
                      Difficulty
                    </label>
                    <select
                      value={difficulty}
                      onChange={(e) => setDifficulty(e.target.value)}
                      disabled={isLoading}
                      className="w-full rounded-lg border border-[#E2E6ED] bg-white px-2.5 py-1.5 text-xs text-[#172033] outline-none focus:border-[#3156A5]"
                    >
                      <option value="conceptual">Conceptual & Analytical</option>
                      <option value="difficult">Challenging / Advanced</option>
                      <option value="basic">Factual & Definitions</option>
                      <option value="mixed">Mixed Comprehensive</option>
                    </select>
                  </div>

                  {/* Question Count */}
                  <div>
                    <label className="mb-1 block text-xs font-medium text-[#475569]">
                      Questions
                    </label>
                    <select
                      value={questionCount}
                      onChange={(e) => setQuestionCount(Number(e.target.value))}
                      disabled={isLoading}
                      className="w-full rounded-lg border border-[#E2E6ED] bg-white px-2.5 py-1.5 text-xs text-[#172033] outline-none focus:border-[#3156A5]"
                    >
                      <option value={3}>3 Questions</option>
                      <option value={5}>5 Questions</option>
                      <option value={10}>10 Questions</option>
                    </select>
                  </div>

                  {/* Topic */}
                  <div>
                    <label className="mb-1 block text-xs font-medium text-[#475569]">
                      Topic Focus (Optional)
                    </label>
                    <input
                      type="text"
                      placeholder="e.g. EIA stages, scoping..."
                      value={topic}
                      onChange={(e) => setTopic(e.target.value)}
                      disabled={isLoading}
                      className="w-full rounded-lg border border-[#E2E6ED] bg-white px-2.5 py-1.5 text-xs text-[#172033] outline-none focus:border-[#3156A5] placeholder:text-[#94A3B8]"
                    />
                  </div>
                </div>

                <div className="mt-4 flex items-center justify-between border-t border-[#F1F5F9] pt-4">
                  <p className="text-[11px] text-[#94A3B8]">
                    Generated quizzes are automatically recorded in your Quiz History below.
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
                        <span>Formulating Questions...</span>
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
                    Retrieving key passages, analyzing concepts, and generating concept test questions with answers and citations.
                  </p>
                </div>
              )}

              {/* Active Quiz Cards Display */}
              {!isLoading && activeQuiz && (
                <div className="space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rounded-md bg-[#EEF3FC] px-2.5 py-1 text-xs font-semibold text-[#3156A5]">
                        {activeQuiz.title}
                      </span>
                      <span className="rounded-md bg-[#F1F5F9] px-2.5 py-1 text-xs font-medium text-[#475569]">
                        {activeQuiz.questions.length} Questions
                      </span>
                      <span className="rounded-md bg-[#EBF5FB] px-2.5 py-1 text-xs font-medium text-[#0284C7] capitalize">
                        {activeQuiz.difficulty}
                      </span>
                      <span className="text-[11px] text-[#94A3B8]">
                        Created {formatTimestamp(activeQuiz.createdAt)}
                      </span>
                    </div>
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => handleCopyMarkdown(activeQuiz)}
                      className="gap-1.5 text-xs"
                    >
                      {copied ? <Check size={14} className="text-emerald-600" /> : <Copy size={14} />}
                      <span>{copied ? 'Copied' : 'Copy Quiz'}</span>
                    </Button>
                  </div>

                  {/* Question Cards or Fallback Markdown View */}
                  {activeQuiz.questions && activeQuiz.questions.length > 0 ? (
                    <div className="space-y-4">
                      {activeQuiz.questions.map((q, idx) => {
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

                            <div className="mt-3 whitespace-pre-wrap font-sans text-sm font-medium leading-relaxed text-[#172033]">
                              {q.question}
                            </div>

                            {/* Revealable Answer Key Section */}
                            {isRevealed && (
                              <div className="mt-4 rounded-lg border border-emerald-200 bg-emerald-50/70 p-3.5 text-xs text-[#065F46]">
                                <p className="font-semibold text-emerald-900">Answer Key & Guidance:</p>
                                <p className="mt-1 whitespace-pre-wrap leading-relaxed text-[#047857]">
                                  {q.hint_or_answer || 'Check the supporting citation pages for exact explanation.'}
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
                                <span>{isRevealed ? 'Hide Answer Key' : 'Reveal Answer Key'}</span>
                              </button>

                              <button
                                type="button"
                                onClick={() => askAgent(`Explain this question in detail: ${q.question}`)}
                                className="inline-flex items-center gap-1.5 text-xs font-medium text-[#64748B] transition-colors hover:text-[#172033]"
                              >
                                <MessageSquare size={13} />
                                <span>Discuss with Agent in Chat</span>
                              </button>
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  ) : activeQuiz.raw_content ? (
                    <div className="rounded-xl border border-[#E2E6ED] bg-white p-6 shadow-xs">
                      <div className="mb-3 border-b border-[#F1F5F9] pb-2 text-xs font-semibold text-[#172033]">
                        Generated Questions & Content:
                      </div>
                      <div className="whitespace-pre-wrap font-sans text-sm leading-relaxed text-[#172033]">
                        {activeQuiz.raw_content}
                      </div>
                    </div>
                  ) : null}

                  {/* Supporting Citations Footer */}
                  {activeQuiz.supporting_citations && activeQuiz.supporting_citations.length > 0 && (
                    <div className="rounded-xl border border-[#E2E6ED] bg-[#F8FAFC] p-4 text-xs text-[#64748B]">
                      <div className="flex items-center gap-1.5 font-medium text-[#475569]">
                        <BookOpen size={14} />
                        <span>Supporting Citations from Documents:</span>
                      </div>
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {activeQuiz.supporting_citations.map((c, i) => (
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

              {/* Empty state when no quiz has been generated yet */}
              {!isLoading && !activeQuiz && (
                <EmptyState
                  icon={<GraduationCap size={24} />}
                  title="Ready to Test Your Understanding"
                  description="Configure your options above and click 'Generate Quiz'. Your questions, answers, and citations will appear here."
                />
              )}
            </>
          )}

          {/* TAB 2: QUIZ HISTORY LIST */}
          {activeTab === 'history' && (
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-[#172033]">Saved Quizzes</h3>
                  <p className="text-xs text-[#94A3B8]">Review past quizzes, inspect questions, and test your memory</p>
                </div>
                {savedQuizzes.length > 0 && (
                  <span className="text-xs text-[#64748B] font-medium">
                    {savedQuizzes.length} saved quiz{savedQuizzes.length > 1 ? 'zes' : ''}
                  </span>
                )}
              </div>

              {savedQuizzes.length === 0 ? (
                <EmptyState
                  icon={<History size={24} />}
                  title="No Quizzes in History Yet"
                  description="Generate a quiz using the active tab. All generated quizzes are permanently saved here so you can review questions anytime."
                />
              ) : (
                <div className="space-y-3">
                  {savedQuizzes.map((quiz) => (
                    <div
                      key={quiz.id}
                      onClick={() => {
                        setActiveQuiz(quiz)
                        setActiveTab('generate')
                      }}
                      className="group cursor-pointer rounded-xl border border-[#E2E6ED] bg-white p-4 shadow-xs transition-all hover:border-[#CBD5E1]"
                    >
                      <div className="flex items-start justify-between gap-3">
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-2">
                            <h4 className="truncate text-sm font-semibold text-[#172033]">
                              {quiz.title}
                            </h4>
                            <span className="rounded bg-[#EEF3FC] px-2 py-0.5 text-[10px] font-semibold text-[#3156A5]">
                              {quiz.questions.length} Qs
                            </span>
                            <span className="rounded bg-[#EBF5FB] px-2 py-0.5 text-[10px] font-medium text-[#0284C7] capitalize">
                              {quiz.difficulty}
                            </span>
                          </div>

                          <div className="mt-2 flex flex-wrap items-center gap-3 text-xs text-[#64748B]">
                            <span className="flex items-center gap-1 text-[#94A3B8]">
                              <Clock size={12} />
                              <span>{formatTimestamp(quiz.createdAt)}</span>
                            </span>
                            <span>•</span>
                            <span className="truncate max-w-xs text-[#475569]">
                              Scope: {quiz.target_document}
                            </span>
                          </div>

                          {/* Preview of first question */}
                          {quiz.questions[0] && (
                            <p className="mt-2 line-clamp-1 text-xs italic text-[#64748B]">
                              Q1: &ldquo;{quiz.questions[0].question}&rdquo;
                            </p>
                          )}
                        </div>

                        <div className="flex items-center gap-1.5" onClick={(e) => e.stopPropagation()}>
                          <Button
                            variant="ghost"
                            size="sm"
                            onClick={() => handleCopyMarkdown(quiz)}
                            title="Copy Markdown"
                            className="h-8 px-2 text-xs text-[#64748B]"
                          >
                            <Copy size={13} />
                          </Button>
                          <Button
                            variant="ghost"
                            size="icon"
                            onClick={(e) => handleDeleteQuiz(quiz.id, e)}
                            title="Delete quiz"
                            className="h-8 w-8 text-[#94A3B8] hover:text-rose-600"
                          >
                            <Trash2 size={13} />
                          </Button>
                          <Button
                            variant="primary"
                            size="sm"
                            onClick={() => {
                              setActiveQuiz(quiz)
                              setActiveTab('generate')
                            }}
                            className="h-8 gap-1 px-3 text-xs"
                          >
                            <span>Open</span>
                            <ExternalLink size={12} />
                          </Button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
