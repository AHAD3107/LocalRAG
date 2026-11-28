import { useState, useRef, useEffect } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  BookOpen,
  Sparkles,
  GraduationCap,
  FileText,
  Send,
  Plus,
  Trash2,
  Layers,
  HelpCircle,
  Lightbulb,
  FileCheck,
  RotateCcw,
  Loader2,
  Compass,
  ArrowRight,
  Eye,
  EyeOff,
  Workflow,
} from 'lucide-react'
import { getDocuments } from '@/lib/api-client'
import { MainHeader } from '@/components/layout/MainHeader'
import { Button } from '@/components/ui/Button'
import {
  useStudyRoom,
  type SyllabusUnit,
  type TopicStatus,
} from '@/context/StudyRoomContext'
import { AnimatedFlowchart, type FlowchartData } from '@/components/study/AnimatedFlowchart'

type StudyModeTab = 'roadmap' | 'tutor' | 'exam' | 'flashcards' | 'flowchart' | 'materials'
type TutorPersona = 'socratic' | 'eli5' | 'exam_prep' | 'formula'

interface MockExamQuestion {
  id: number
  section: string
  marks: number
  question: string
  model_answer: string
}

interface Flashcard {
  id: number
  front: string
  back: string
  source: string
}

export function StudyRoomPage() {
  const {
    rooms,
    activeRoom,
    createRoom,
    switchRoom,
    addMaterialToRoom,
    removeMaterialFromRoom,
    setRoomUnits,
    updateUnitStatus,
    toggleTopicStatus,
    addTutorMessage,
    clearTutorChat,
  } = useStudyRoom()

  const [activeTab, setActiveTab] = useState<StudyModeTab>('roadmap')
  const [showNewRoomModal, setShowNewRoomModal] = useState(false)
  const [newRoomName, setNewRoomName] = useState('')
  const [newRoomCode, setNewRoomCode] = useState('')
  const [newRoomDesc, setNewRoomDesc] = useState('')
  const [newRoomColor, setNewRoomColor] = useState('emerald')

  // Auto-parse syllabus
  const [isParsingSyllabus, setIsParsingSyllabus] = useState(false)
  const [parseError, setParseError] = useState<string | null>(null)

  // Tutor state
  const [tutorInput, setTutorInput] = useState('')
  const [tutorPersona, setTutorPersona] = useState<TutorPersona>('socratic')
  const [isTutorLoading, setIsTutorLoading] = useState(false)
  const tutorMessagesEndRef = useRef<HTMLDivElement>(null)

  // Exam Simulator state
  const [examTopic, setExamTopic] = useState('')
  const [isExamLoading, setIsExamLoading] = useState(false)
  const [examQuestions, setExamQuestions] = useState<MockExamQuestion[]>([])
  const [examRawContent, setExamRawContent] = useState('')
  const [studentAnswers, setStudentAnswers] = useState<Record<number, string>>({})
  const [revealedSolutions, setRevealedSolutions] = useState<Record<number, boolean>>({})

  // Flashcards state
  const [flashcards, setFlashcards] = useState<Flashcard[]>([
    {
      id: 1,
      front: 'What is Environmental Impact Assessment (EIA)?',
      back: 'A formal systematic process used to identify, predict, and evaluate the environmental impacts of proposed projects before major decisions and commitments are made.',
      source: 'Unit 1, p. 1',
    },
    {
      id: 2,
      front: 'What is Project Screening in EIA?',
      back: 'The first sequential stage that determines whether an environmental impact assessment is mandatory for a project, based on thresholds, category, and scale.',
      source: 'Unit 2, p. 2',
    },
    {
      id: 3,
      front: 'What is Scoping in EIA?',
      back: 'The stage that identifies the critical issues, spatial-temporal boundaries, and terms of reference (ToR) to be investigated in the detailed EIA study.',
      source: 'Unit 2, p. 3',
    },
  ])
  const [cardIndex, setCardIndex] = useState(0)
  const [isCardFlipped, setIsCardFlipped] = useState(false)
  const [isFlashcardLoading, setIsFlashcardLoading] = useState(false)

  // Animated Flowchart state
  const [flowchartData, setFlowchartData] = useState<FlowchartData>({
    title: 'Environmental Impact Assessment (EIA) 7-Stage Process',
    description:
      'Statutory procedural lifecycle from project inception and screening through to post-clearance monitoring.',
    nodes: [
      {
        id: '1',
        label: '1. Project Screening',
        description:
          'Determines whether an EIA is required based on statutory thresholds, project scale, and environmentally sensitive zones.',
        node_type: 'start',
        icon: '🔍',
      },
      {
        id: '2',
        label: '2. Scoping & ToR',
        description:
          'Defines the spatial and temporal boundaries, identifies significant issues, and establishes Terms of Reference.',
        node_type: 'decision',
        icon: '📋',
      },
      {
        id: '3',
        label: '3. Baseline Data Collection',
        description:
          'Quantifies pre-project environmental quality across meteorology, air, water, noise, soil, ecology, and socio-economic domains.',
        node_type: 'process',
        icon: '📊',
      },
      {
        id: '4',
        label: '4. Impact Prediction & EMP',
        description:
          'Forecasts positive and negative impacts using mathematical dispersion models, overlays, and matrices; formulates mitigation plan.',
        node_type: 'process',
        icon: '⚖️',
      },
      {
        id: '5',
        label: '5. Public Consultation',
        description:
          'Conducts mandatory public hearings to present findings, solicit stakeholder feedback, and document grievances.',
        node_type: 'milestone',
        icon: '📢',
      },
      {
        id: '6',
        label: '6. Appraisal & Decision',
        description:
          'Expert Appraisal Committee (EAC) reviews final Environmental Impact Statement (EIS) and issues Environmental Clearance (EC).',
        node_type: 'decision',
        icon: '🏛️',
      },
      {
        id: '7',
        label: '7. Post-Project Monitoring',
        description:
          'Ensures compliance with environmental clearance conditions through half-yearly audits and environmental surveillance.',
        node_type: 'end',
        icon: '✅',
      },
    ],
    edges: [
      { id: 'e1_2', from_node: '1', to_node: '2', label: 'Requires EIA' },
      { id: 'e2_3', from_node: '2', to_node: '3', label: 'Approved ToR' },
      { id: 'e3_4', from_node: '3', to_node: '4', label: 'Baseline Ready' },
      { id: 'e4_5', from_node: '4', to_node: '5', label: 'Draft EIS' },
      { id: 'e5_6', from_node: '5', to_node: '6', label: 'Proceedings' },
      { id: 'e6_7', from_node: '6', to_node: '7', label: 'Clearance Granted' },
    ],
  })
  const [isFlowchartLoading, setIsFlowchartLoading] = useState(false)

  const handleGenerateFlowchart = async (topic: string) => {
    setIsFlowchartLoading(true)
    const doc = activeRoom?.materials?.find((m) => m.category === 'syllabus') || activeRoom?.materials?.[0]
    try {
      const response = await fetch('/api/study-room/flowchart', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          topic,
          doc_id: doc ? doc.document_id : null,
          steps_count: 7,
        }),
      })

      if (!response.ok) {
        throw new Error(`Failed to generate flowchart (HTTP ${response.status})`)
      }

      const data: FlowchartData = await response.json()
      if (data.nodes && data.nodes.length > 0) {
        setFlowchartData(data)
      }
    } catch (err) {
      console.error('Flowchart synthesis error:', err)
    } finally {
      setIsFlowchartLoading(false)
    }
  }

  // Document Library query
  const documents = useQuery({
    queryKey: ['documents'],
    queryFn: getDocuments,
  })

  useEffect(() => {
    tutorMessagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [activeRoom?.tutorMessages, isTutorLoading])

  if (!activeRoom) {
    return (
      <div className="flex h-full items-center justify-center bg-white p-6">
        <Loader2 className="animate-spin text-[#3156A5]" size={32} />
      </div>
    )
  }

  // Calculate Progress
  const totalTopics = activeRoom.units.reduce((acc, u) => acc + u.topics.length, 0)
  const masteredTopics = activeRoom.units.reduce(
    (acc, u) => acc + u.topics.filter((t) => t.status === 'mastered').length,
    0,
  )
  const progressPercent = totalTopics > 0 ? Math.round((masteredTopics / totalTopics) * 100) : 0

  const handleCreateRoom = (e: React.FormEvent) => {
    e.preventDefault()
    if (!newRoomName.trim()) return
    createRoom(newRoomName, newRoomCode || 'CRS-101', newRoomDesc, newRoomColor)
    setNewRoomName('')
    setNewRoomCode('')
    setNewRoomDesc('')
    setShowNewRoomModal(false)
  }

  const handleAutoExtractSyllabus = async () => {
    setIsParsingSyllabus(true)
    setParseError(null)

    // Check if room has syllabus material or any document
    const syllabusDoc =
      activeRoom.materials.find((m) => m.category === 'syllabus') || activeRoom.materials[0]

    try {
      const response = await fetch('/api/study-room/parse-syllabus', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          document_id: syllabusDoc ? syllabusDoc.document_id : null,
        }),
      })

      if (!response.ok) {
        throw new Error(`Failed to parse syllabus (HTTP ${response.status})`)
      }

      const data = await response.json()
      if (data.units && data.units.length > 0) {
        const formattedUnits: SyllabusUnit[] = data.units.map(
          (u: { unit_number: number; title: string; topics: string[] }, idx: number) => ({
            id: `unit_${Date.now()}_${idx}`,
            unit_number: u.unit_number || idx + 1,
            title: u.title || `Unit ${idx + 1}`,
            status: 'to_study' as TopicStatus,
            topics: (u.topics || []).map((t: string, tIdx: number) => ({
              id: `t_${idx}_${tIdx}`,
              title: t,
              status: 'to_study' as TopicStatus,
            })),
          }),
        )
        setRoomUnits(activeRoom.id, formattedUnits)
      }
    } catch (err) {
      setParseError(err instanceof Error ? err.message : String(err))
    } finally {
      setIsParsingSyllabus(false)
    }
  }

  const handleTutorSend = async () => {
    const q = tutorInput.trim()
    if (!q || isTutorLoading) return

    addTutorMessage(activeRoom.id, {
      role: 'student',
      content: q,
      persona: tutorPersona,
    })
    setTutorInput('')
    setIsTutorLoading(true)

    // Document scope: first textbook/syllabus in room if any
    const scopeDoc = activeRoom.materials[0]?.document_id

    try {
      const response = await fetch('/api/study-room/tutor', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: q,
          persona: tutorPersona,
          doc_id: scopeDoc || null,
        }),
      })

      if (!response.ok) {
        throw new Error(`Tutor service error (${response.status})`)
      }

      const data = await response.json()
      addTutorMessage(activeRoom.id, {
        role: 'tutor',
        content: data.answer || 'I could not generate an explanation for that query.',
        persona: tutorPersona,
        citations: data.citations || [],
      })
    } catch (err) {
      addTutorMessage(activeRoom.id, {
        role: 'tutor',
        content: `Error: Unable to connect with offline tutor. Please verify Ollama is active. (${err instanceof Error ? err.message : String(err)})`,
        persona: tutorPersona,
      })
    } finally {
      setIsTutorLoading(false)
    }
  }

  const handleGenerateExam = async () => {
    setIsExamLoading(true)
    setRevealedSolutions({})
    setStudentAnswers({})

    const scopeDoc = activeRoom.materials[0]?.document_id

    try {
      const response = await fetch('/api/study-room/mock-exam', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          topic: examTopic.trim() || activeRoom.name,
          doc_id: scopeDoc || null,
        }),
      })

      if (!response.ok) {
        throw new Error(`Exam generation failed (${response.status})`)
      }

      const data = await response.json()
      setExamQuestions(data.questions || [])
      setExamRawContent(data.raw_content || '')
    } catch {
      // fallback sample
      setExamQuestions([
        {
          id: 1,
          section: 'Part A (Short - 2 Marks)',
          marks: 2,
          question: 'Define the term "Screening" in an Environmental Impact Assessment.',
          model_answer:
            'Screening is the initial sequential stage of EIA that determines whether a proposed development project requires a comprehensive or rapid environmental impact assessment based on regulatory thresholds, project scale, and ecological sensitivity.',
        },
        {
          id: 2,
          section: 'Part A (Short - 2 Marks)',
          marks: 2,
          question: 'Differentiate between Baseline Environmental Study and Environmental Monitoring.',
          model_answer:
            'Baseline studies establish pre-project ambient environmental conditions before development begins, whereas environmental monitoring continuously observes residual post-commissioning impacts to verify compliance with mitigation standards.',
        },
        {
          id: 3,
          section: 'Part B (Analytical - 10 Marks)',
          marks: 10,
          question:
            'Elaborate on the sequential steps involved in the EIA methodology. Describe the significance of public consultation.',
          model_answer:
            '1. Screening: Categorization of projects into Category A / B.\n2. Scoping: Defining spatial boundaries and Terms of Reference (ToR).\n3. Baseline Data Collection: Sampling air, water, noise, ecology, socio-economics.\n4. Impact Prediction & Mitigation: Matrix and Leopold methods.\n5. Public Consultation: Transparent public hearing addressing local community concerns.\n6. EMP & Environmental Clearance (EC) Review.',
        },
      ])
    } finally {
      setIsExamLoading(false)
    }
  }

  const handleGenerateFlashcards = async () => {
    setIsFlashcardLoading(true)
    const scopeDoc = activeRoom.materials[0]?.document_id

    try {
      const response = await fetch('/api/study-room/flashcards', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          topic: activeRoom.name,
          doc_id: scopeDoc || null,
          count: 6,
        }),
      })

      if (!response.ok) throw new Error('Failed to generate flashcards')
      const data = await response.json()
      if (data.cards && data.cards.length > 0) {
        setFlashcards(data.cards)
        setCardIndex(0)
        setIsCardFlipped(false)
      }
    } catch {
      // keep existing
    } finally {
      setIsFlashcardLoading(false)
    }
  }

  return (
    <div className="flex h-full flex-col bg-white">
      {/* Top Header & Room Bar */}
      <MainHeader
        title={`Study Room: ${activeRoom.name}`}
        subtitle={`${activeRoom.code} • 100% Offline AI Mentor & Learning Studio`}
      />

      {/* Student Quick-Start Compass */}
      <div className="border-b border-[#E2E6ED] bg-[#F8FAFC] px-6 py-3.5">
        <div className={`mx-auto ${activeTab === 'flowchart' ? 'max-w-[1600px] w-full' : 'max-w-6xl'}`}>
          <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
            <div className="min-w-0">
              <h2 className="text-sm font-bold text-[#172033] flex items-center gap-2">
                <span>📚</span>
                <span>{activeRoom.name}</span>
                <span className="rounded bg-[#EEF3FC] px-1.5 py-0.5 font-mono text-[11px] font-bold text-[#3156A5]">
                  {activeRoom.code}
                </span>
              </h2>
              <p className="mt-0.5 text-xs text-[#64748B]">
                100% offline study room powered by your local notes. Choose an activity below to get started:
              </p>
            </div>

            {/* Room Selector & New Room */}
            <div className="flex items-center gap-2 shrink-0">
              <select
                value={activeRoom.id}
                onChange={(e) => switchRoom(e.target.value)}
                className="rounded-lg border border-[#E2E6ED] bg-white py-1.5 pl-2.5 pr-7 text-xs font-semibold text-[#172033] outline-none focus:border-[#3156A5]"
              >
                {rooms.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name}
                  </option>
                ))}
              </select>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => setShowNewRoomModal(true)}
                className="h-8 gap-1 px-2 text-xs"
              >
                <Plus size={13} />
                <span>New Room</span>
              </Button>
            </div>
          </div>

          {/* 6 Clean Visual Action Cards */}
          <div className="mt-3 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
            {[
              { id: 'roadmap', label: '1. Roadmap', desc: 'Track syllabus', icon: Compass },
              { id: 'tutor', label: '2. AI Tutor', desc: 'Ask any doubt', icon: GraduationCap },
              { id: 'flowchart', label: '3. Flowchart', desc: 'Visual concepts', icon: Workflow },
              { id: 'exam', label: '4. Practice Exam', desc: 'University tests', icon: FileCheck },
              { id: 'flashcards', label: '5. Flashcards', desc: 'Quick memory', icon: Layers },
              { id: 'materials', label: '6. Notes & PDFs', desc: 'Attached files', icon: BookOpen },
            ].map((action) => {
              const Icon = action.icon
              const isActive = activeTab === action.id
              return (
                <button
                  key={action.id}
                  type="button"
                  onClick={() => setActiveTab(action.id as StudyModeTab)}
                  className={`flex flex-col items-start rounded-xl border p-2.5 text-left transition-all ${
                    isActive
                      ? 'border-[#3156A5] bg-[#EEF3FC] text-[#3156A5] shadow-xs'
                      : 'border-[#E2E6ED] bg-white text-[#475569] hover:border-[#CBD5E1] hover:bg-[#F8FAFC]'
                  }`}
                >
                  <div className="flex w-full items-center justify-between">
                    <Icon size={16} className={isActive ? 'text-[#3156A5]' : 'text-[#64748B]'} />
                    {action.id === 'roadmap' && (
                      <span className="font-mono text-[10px] font-bold text-emerald-600">
                        {progressPercent}%
                      </span>
                    )}
                  </div>
                  <span className="mt-1.5 text-xs font-bold">{action.label}</span>
                  <span className="text-[10px] text-[#94A3B8]">{action.desc}</span>
                </button>
              )
            })}
          </div>
        </div>
      </div>

      {/* Main Content Area */}
      <div className="flex-1 overflow-y-auto p-6">
        <div className={`mx-auto space-y-6 ${activeTab === 'flowchart' ? 'max-w-[1600px] w-full' : 'max-w-6xl'}`}>
          {/* TAB 1: SYLLABUS ROADMAP */}
          {activeTab === 'roadmap' && (
            <div className="space-y-6">
              {/* Dynamic Mastery Dashboard Banner */}
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-5 rounded-2xl border border-slate-200/80 bg-gradient-to-r from-white via-[#F8FAFC] to-[#EEF3FC] p-6 shadow-xs">
                <div className="flex items-center gap-4">
                  {/* Circular Radial SVG Meter */}
                  <div className="relative flex h-16 w-16 shrink-0 items-center justify-center">
                    <svg className="h-16 w-16 -rotate-90 transform" viewBox="0 0 36 36">
                      <path
                        className="text-[#E2E6ED]"
                        strokeWidth="3.5"
                        stroke="currentColor"
                        fill="none"
                        d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"
                      />
                      <path
                        className="text-[#3156A5] transition-all duration-700 ease-out"
                        strokeDasharray={`${progressPercent}, 100`}
                        strokeWidth="3.5"
                        strokeLinecap="round"
                        stroke="currentColor"
                        fill="none"
                        d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"
                      />
                    </svg>
                    <span className="absolute font-mono text-xs font-bold text-[#172033]">
                      {progressPercent}%
                    </span>
                  </div>

                  <div>
                    <h3 className="text-base font-bold text-[#172033]">
                      Curriculum Progress: {activeRoom.name}
                    </h3>
                    <p className="mt-0.5 text-xs text-[#64748B]">
                      {masteredTopics} of {totalTopics} syllabus concepts mastered •{' '}
                      {activeRoom.materials.length} attached documents
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <Button
                    variant="primary"
                    size="sm"
                    onClick={handleAutoExtractSyllabus}
                    disabled={isParsingSyllabus}
                    className="gap-1.5 text-xs shadow-xs"
                  >
                    {isParsingSyllabus ? (
                      <>
                        <Loader2 size={13} className="animate-spin" />
                        <span>AI Extracting Syllabus...</span>
                      </>
                    ) : (
                      <>
                        <Sparkles size={13} />
                        <span>Auto-Extract Units from Syllabus PDF</span>
                      </>
                    )}
                  </Button>
                </div>
              </div>

              {parseError && (
                <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700">
                  {parseError}
                </div>
              )}

              {/* Units List */}
              <div className="space-y-4">
                {activeRoom.units.map((unit) => {
                  const statusColors = {
                    mastered: 'bg-emerald-50 text-emerald-700 border-emerald-200',
                    in_progress: 'bg-blue-50 text-blue-700 border-blue-200',
                    to_study: 'bg-slate-50 text-slate-600 border-slate-200',
                  }

                  return (
                    <div
                      key={unit.id}
                      className="rounded-xl border border-[#E2E6ED] bg-white p-5 shadow-xs"
                    >
                      <div className="flex items-start justify-between gap-3 border-b border-[#F1F5F9] pb-3">
                        <div className="flex items-center gap-2">
                          <span className="flex h-6 w-6 items-center justify-center rounded-full bg-[#EEF3FC] text-xs font-bold text-[#3156A5]">
                            {unit.unit_number}
                          </span>
                          <h4 className="text-sm font-bold text-[#172033]">{unit.title}</h4>
                        </div>

                        <div className="flex items-center gap-2">
                          <select
                            value={unit.status}
                            onChange={(e) =>
                              updateUnitStatus(activeRoom.id, unit.id, e.target.value as TopicStatus)
                            }
                            className={`rounded-md border px-2 py-0.5 text-xs font-semibold capitalize outline-none ${
                              statusColors[unit.status]
                            }`}
                          >
                            <option value="to_study">To Study</option>
                            <option value="in_progress">In Progress</option>
                            <option value="mastered">Mastered</option>
                          </select>
                        </div>
                      </div>

                      {/* Topics Checklist */}
                      <div className="mt-3 space-y-2">
                        {unit.topics.map((t) => {
                          const isMastered = t.status === 'mastered'
                          const isInProgress = t.status === 'in_progress'

                          return (
                            <div
                              key={t.id}
                              onClick={() => toggleTopicStatus(activeRoom.id, unit.id, t.id)}
                              className="flex cursor-pointer items-center justify-between rounded-lg p-2 transition-colors hover:bg-[#F8FAFC]"
                            >
                              <div className="flex items-center gap-2.5">
                                <input
                                  type="checkbox"
                                  checked={isMastered}
                                  onChange={() => {}}
                                  className="h-4 w-4 rounded border-slate-300 text-[#3156A5] focus:ring-[#3156A5]"
                                />
                                <span
                                  className={`text-xs ${
                                    isMastered
                                      ? 'text-slate-400 line-through'
                                      : 'font-medium text-[#172033]'
                                  }`}
                                >
                                  {t.title}
                                </span>
                              </div>

                              <span
                                className={`rounded px-1.5 py-0.2 text-[10px] font-semibold capitalize ${
                                  isMastered
                                    ? 'bg-emerald-100 text-emerald-800'
                                    : isInProgress
                                    ? 'bg-blue-100 text-blue-800'
                                    : 'bg-slate-100 text-slate-600'
                                }`}
                              >
                                {t.status.replace('_', ' ')}
                              </span>
                            </div>
                          )
                        })}
                      </div>

                      {/* Unit Quick Actions */}
                      <div className="mt-4 flex items-center justify-between border-t border-[#F1F5F9] pt-3 text-xs">
                        <button
                          type="button"
                          onClick={() => {
                            setActiveTab('tutor')
                            setTutorInput(`Explain the core concepts and principles of ${unit.title}`)
                          }}
                          className="flex items-center gap-1 font-medium text-[#3156A5] hover:underline"
                        >
                          <span>Ask AI Tutor about this Unit</span>
                          <ArrowRight size={12} />
                        </button>

                        <button
                          type="button"
                          onClick={() => {
                            setActiveTab('exam')
                            setExamTopic(unit.title)
                          }}
                          className="flex items-center gap-1 text-[#64748B] hover:text-[#172033]"
                        >
                          <FileCheck size={13} />
                          <span>Generate Mock Exam for Unit {unit.unit_number}</span>
                        </button>
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          {/* TAB 2: SOCRATIC AI TUTOR */}
          {activeTab === 'tutor' && (
            <div className="flex h-[calc(100vh-230px)] flex-col rounded-xl border border-[#E2E6ED] bg-white shadow-xs">
              {/* Persona Bar */}
              <div className="flex items-center justify-between border-b border-[#E2E6ED] bg-[#F8FAFC] px-4 py-2.5">
                <div className="flex items-center gap-1.5 text-xs">
                  <span className="font-semibold text-[#172033]">Tutor Persona:</span>
                  {[
                    { id: 'socratic', label: 'Socratic Mentor', icon: GraduationCap },
                    { id: 'eli5', label: 'ELI5 Analogy', icon: Lightbulb },
                    { id: 'exam_prep', label: 'Exam Layout', icon: FileCheck },
                    { id: 'formula', label: 'Proofs & Derivation', icon: HelpCircle },
                  ].map((p) => {
                    const Icon = p.icon
                    const isSelected = tutorPersona === p.id
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => setTutorPersona(p.id as TutorPersona)}
                        className={`flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition-colors ${
                          isSelected
                            ? 'bg-[#3156A5] text-white shadow-xs'
                            : 'bg-white text-[#64748B] hover:text-[#172033] border border-[#E2E6ED]'
                        }`}
                      >
                        <Icon size={12} />
                        <span>{p.label}</span>
                      </button>
                    )
                  })}
                </div>

                <button
                  type="button"
                  onClick={() => clearTutorChat(activeRoom.id)}
                  className="text-xs text-[#94A3B8] hover:text-rose-600"
                >
                  Clear Chat
                </button>
              </div>

              {/* Chat Messages */}
              <div className="flex-1 overflow-y-auto p-4 space-y-4">
                {activeRoom.tutorMessages.length === 0 && (
                  <div className="py-12 text-center">
                    <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-[#EEF3FC] text-[#3156A5]">
                      <GraduationCap size={24} />
                    </div>
                    <h4 className="mt-3 text-sm font-bold text-[#172033]">
                      Your Offline AI Tutor is Ready
                    </h4>
                    <p className="mx-auto mt-1 max-w-sm text-xs leading-relaxed text-[#64748B]">
                      Ask any question about your course materials or click a prompt to start:
                    </p>
                    <div className="mt-4 flex flex-wrap justify-center gap-2">
                      {[
                        'Explain the EIA screening process with a simple analogy',
                        'What are the 7 main stages of an Environmental Assessment?',
                        'How do I structure a 10-mark answer for full marks?',
                      ].map((prompt) => (
                        <button
                          key={prompt}
                          type="button"
                          onClick={() => {
                            setTutorInput(prompt)
                          }}
                          className="rounded-lg border border-[#E2E6ED] bg-[#F8FAFC] px-3 py-1.5 text-xs text-[#334155] transition-colors hover:border-[#3156A5] hover:bg-[#EEF3FC] hover:text-[#3156A5]"
                        >
                          💡 {prompt}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {activeRoom.tutorMessages.map((msg) => (
                  <div
                    key={msg.id}
                    className={`flex gap-3 ${msg.role === 'student' ? 'justify-end' : 'justify-start'}`}
                  >
                    {msg.role === 'tutor' && (
                      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#EEF3FC] text-[#3156A5]">
                        <GraduationCap size={18} />
                      </div>
                    )}
                    <div
                      className={`max-w-[85%] rounded-xl px-4 py-3 text-xs leading-relaxed ${
                        msg.role === 'student'
                          ? 'bg-[#3156A5] text-white'
                          : 'border border-[#E2E6ED] bg-white text-[#172033] shadow-xs'
                      }`}
                    >
                      <div className="whitespace-pre-wrap">{msg.content}</div>

                      {msg.citations && msg.citations.length > 0 && (
                        <div className="mt-2.5 border-t border-[#E2E6ED] pt-2 text-[10px] text-[#64748B]">
                          <span className="font-semibold text-[#475569]">Sources: </span>
                          {msg.citations.join(' • ')}
                        </div>
                      )}
                    </div>
                  </div>
                ))}

                {isTutorLoading && (
                  <div className="flex items-center gap-2 text-xs text-[#64748B]">
                    <Loader2 size={15} className="animate-spin text-[#3156A5]" />
                    <span>Tutor is formulating step-by-step guidance...</span>
                  </div>
                )}
                <div ref={tutorMessagesEndRef} />
              </div>

              {/* Input Area */}
              <div className="border-t border-[#E2E6ED] p-3">
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    value={tutorInput}
                    onChange={(e) => setTutorInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleTutorSend()
                    }}
                    placeholder={`Ask your ${tutorPersona} tutor (e.g. "Explain screening stages with an analogy")...`}
                    disabled={isTutorLoading}
                    className="flex-1 rounded-lg border border-[#E2E6ED] bg-white px-3 py-2 text-xs text-[#172033] outline-none placeholder:text-[#94A3B8] focus:border-[#3156A5]"
                  />
                  <Button
                    variant="primary"
                    size="sm"
                    onClick={handleTutorSend}
                    disabled={!tutorInput.trim() || isTutorLoading}
                    className="h-9 px-3"
                  >
                    <Send size={14} />
                  </Button>
                </div>
              </div>
            </div>
          )}

          {/* TAB 3: EXAM SIMULATOR */}
          {activeTab === 'exam' && (
            <div className="space-y-6">
              {/* Exam Generator Bar */}
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between rounded-xl border border-[#E2E6ED] bg-white p-4 shadow-xs">
                <div className="flex-1 max-w-md">
                  <label className="mb-1 block text-xs font-semibold text-[#172033]">
                    Exam Scope / Topic
                  </label>
                  <input
                    type="text"
                    value={examTopic}
                    onChange={(e) => setExamTopic(e.target.value)}
                    placeholder={`e.g. ${activeRoom.name} Unit 1 & 2`}
                    className="w-full rounded-lg border border-[#E2E6ED] px-3 py-1.5 text-xs text-[#172033] outline-none focus:border-[#3156A5]"
                  />
                </div>

                <div className="flex items-end">
                  <Button
                    variant="primary"
                    onClick={handleGenerateExam}
                    disabled={isExamLoading}
                    className="gap-2 text-xs"
                  >
                    {isExamLoading ? (
                      <>
                        <Loader2 size={14} className="animate-spin" />
                        <span>Generating Paper...</span>
                      </>
                    ) : (
                      <>
                        <FileCheck size={14} />
                        <span>Generate University Exam Paper</span>
                      </>
                    )}
                  </Button>
                </div>
              </div>

              {/* Questions List */}
              {examQuestions.length > 0 ? (
                <div className="space-y-5">
                  <div className="flex items-center justify-between border-b border-[#E2E6ED] pb-2">
                    <h3 className="text-sm font-bold text-[#172033]">
                      University Mock Examination Paper
                    </h3>
                    <span className="text-xs text-[#64748B]">Time: 45 Mins • Max Marks: 20</span>
                  </div>

                  {examQuestions.map((q) => {
                    const isRevealed = revealedSolutions[q.id]
                    return (
                      <div
                        key={q.id}
                        className="rounded-xl border border-[#E2E6ED] bg-white p-5 shadow-xs"
                      >
                        <div className="flex items-center justify-between">
                          <span className="rounded bg-[#EEF3FC] px-2 py-0.5 text-[11px] font-bold text-[#3156A5]">
                            {q.section}
                          </span>
                          <span className="font-mono text-xs font-bold text-[#64748B]">
                            [{q.marks} Marks]
                          </span>
                        </div>

                        <p className="mt-3 text-sm font-semibold leading-relaxed text-[#172033]">
                          Q{q.id}. {q.question}
                        </p>

                        {/* Student Self-Answer Workspace */}
                        <div className="mt-3">
                          <textarea
                            rows={3}
                            placeholder="Type your answer here to practice before checking model answer..."
                            value={studentAnswers[q.id] || ''}
                            onChange={(e) =>
                              setStudentAnswers((prev) => ({ ...prev, [q.id]: e.target.value }))
                            }
                            className="w-full rounded-lg border border-[#E2E6ED] bg-[#F8FAFC] p-2.5 text-xs text-[#172033] outline-none focus:border-[#3156A5]"
                          />
                        </div>

                        {/* Model Solution Reveal */}
                        {isRevealed && (
                          <div className="mt-4 rounded-lg border border-emerald-200 bg-emerald-50/70 p-3.5 text-xs text-emerald-950">
                            <p className="font-bold text-emerald-900">
                              University Model Answer & Scoring Rubric:
                            </p>
                            <div className="mt-1.5 whitespace-pre-wrap leading-relaxed text-[#047857]">
                              {q.model_answer}
                            </div>
                          </div>
                        )}

                        <div className="mt-3 flex items-center justify-between border-t border-[#F1F5F9] pt-2.5">
                          <button
                            type="button"
                            onClick={() =>
                              setRevealedSolutions((prev) => ({ ...prev, [q.id]: !prev[q.id] }))
                            }
                            className="inline-flex items-center gap-1.5 text-xs font-medium text-[#3156A5] hover:underline"
                          >
                            {isRevealed ? <EyeOff size={13} /> : <Eye size={13} />}
                            <span>{isRevealed ? 'Hide Model Solution' : 'View Model Solution'}</span>
                          </button>

                          <button
                            type="button"
                            onClick={() => {
                              setActiveTab('tutor')
                              setTutorInput(`How do I answer this exam question for full marks: ${q.question}`)
                            }}
                            className="text-xs text-[#64748B] hover:text-[#172033]"
                          >
                            Ask Tutor for Exam Tips →
                          </button>
                        </div>
                      </div>
                    )
                  })}
                </div>
              ) : examRawContent ? (
                <div className="rounded-xl border border-[#E2E6ED] bg-white p-6 shadow-xs">
                  <div className="flex items-center justify-between border-b border-[#E2E6ED] pb-3">
                    <h3 className="text-sm font-bold text-[#172033]">
                      University Mock Examination Paper
                    </h3>
                  </div>
                  <div className="mt-4 whitespace-pre-wrap text-xs leading-relaxed text-[#172033]">
                    {examRawContent}
                  </div>
                </div>
              ) : (
                <div className="rounded-xl border border-[#E2E6ED] bg-white p-12 text-center shadow-xs">
                  <FileCheck size={28} className="mx-auto text-[#CBD5E1]" />
                  <h4 className="mt-3 text-sm font-semibold text-[#172033]">
                    Ready to Test Exam Readiness
                  </h4>
                  <p className="mx-auto mt-1 max-w-sm text-xs leading-5 text-[#64748B]">
                    Click &ldquo;Generate University Exam Paper&rdquo; above to simulate real exam questions,
                    marks distribution, and official model answers.
                  </p>
                </div>
              )}
            </div>
          )}

          {/* TAB 4: FLASHCARDS */}
          {activeTab === 'flashcards' && (
            <div className="space-y-6">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-bold text-[#172033]">Active Recall Flashcard Desk</h3>
                  <p className="text-xs text-[#94A3B8]">
                    Card {cardIndex + 1} of {flashcards.length}
                  </p>
                </div>

                <Button
                  variant="secondary"
                  size="sm"
                  onClick={handleGenerateFlashcards}
                  disabled={isFlashcardLoading}
                  className="gap-1.5 text-xs"
                >
                  {isFlashcardLoading ? <Loader2 size={13} className="animate-spin" /> : <Sparkles size={13} />}
                  <span>Generate AI Cards</span>
                </Button>
              </div>

              {/* 3D Flip Card Container */}
              {flashcards.length > 0 && (
                <div
                  onClick={() => setIsCardFlipped(!isCardFlipped)}
                  className="group relative flex min-h-[220px] cursor-pointer flex-col justify-between rounded-2xl border border-[#CBD5E1] bg-gradient-to-br from-white to-[#F8FAFC] p-8 shadow-sm transition-all hover:border-[#3156A5] hover:shadow-md"
                >
                  <div className="flex items-center justify-between">
                    <span className="rounded-full bg-[#EEF3FC] px-2.5 py-0.5 text-[11px] font-bold text-[#3156A5]">
                      {isCardFlipped ? 'Answer & Explanation' : 'Concept Question'}
                    </span>
                    <span className="text-[11px] text-[#94A3B8]">Click card to flip ↺</span>
                  </div>

                  <div className="py-6 text-center">
                    <p className="text-base font-semibold leading-relaxed text-[#172033]">
                      {isCardFlipped ? flashcards[cardIndex].back : flashcards[cardIndex].front}
                    </p>
                  </div>

                  <div className="flex items-center justify-between text-xs text-[#64748B]">
                    <span>Source: {flashcards[cardIndex].source || 'Course Material'}</span>
                    <span className="font-medium text-[#3156A5]">
                      {isCardFlipped ? 'Tap to see Question' : 'Tap to Reveal Answer'}
                    </span>
                  </div>
                </div>
              )}

              {/* Navigation Controls */}
              <div className="flex items-center justify-between">
                <Button
                  variant="secondary"
                  onClick={() => {
                    setIsCardFlipped(false)
                    setCardIndex((prev) => (prev > 0 ? prev - 1 : flashcards.length - 1))
                  }}
                  className="text-xs"
                >
                  ← Previous Card
                </Button>

                <Button
                  variant="secondary"
                  onClick={() => setIsCardFlipped(!isCardFlipped)}
                  className="text-xs"
                >
                  <RotateCcw size={13} className="mr-1" />
                  Flip Card
                </Button>

                <Button
                  variant="primary"
                  onClick={() => {
                    setIsCardFlipped(false)
                    setCardIndex((prev) => (prev < flashcards.length - 1 ? prev + 1 : 0))
                  }}
                  className="text-xs"
                >
                  Next Card →
                </Button>
              </div>
            </div>
          )}

          {/* TAB 5: ANIMATED FLOWCHART MAKER */}
          {activeTab === 'flowchart' && (
            <AnimatedFlowchart
              data={flowchartData}
              isLoading={isFlowchartLoading}
              onGenerateNew={handleGenerateFlowchart}
              onAskTutor={(question) => {
                setActiveTab('tutor')
                setTutorInput(question)
              }}
            />
          )}

          {/* TAB 6: ROOM MATERIALS */}
          {activeTab === 'materials' && (
            <div className="space-y-6">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-bold text-[#172033]">Attached Course Materials</h3>
                  <p className="text-xs text-[#94A3B8]">
                    The offline AI tutor and exam generator study strictly from these documents
                  </p>
                </div>
              </div>

              {/* Current Materials List */}
              <div className="space-y-3">
                {activeRoom.materials.map((mat) => {
                  const categoryLabels = {
                    syllabus: '📋 Syllabus',
                    textbook: '📚 Core Textbook',
                    notes: '📝 Class Notes',
                    exam: '🎯 Past Exam Papers',
                  }

                  return (
                    <div
                      key={mat.document_id}
                      className="flex items-center justify-between rounded-xl border border-[#E2E6ED] bg-white p-4 shadow-xs"
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#EEF3FC] text-[#3156A5]">
                          <FileText size={18} />
                        </div>
                        <div className="min-w-0">
                          <p className="truncate text-xs font-bold text-[#172033]">
                            {mat.filename}
                          </p>
                          <span className="text-[11px] font-medium text-[#64748B]">
                            {categoryLabels[mat.category]}
                          </span>
                        </div>
                      </div>

                      <Button
                        variant="ghost"
                        size="icon"
                        onClick={() => removeMaterialFromRoom(activeRoom.id, mat.document_id)}
                        className="text-slate-400 hover:text-rose-600"
                        title="Remove from room"
                      >
                        <Trash2 size={14} />
                      </Button>
                    </div>
                  )
                })}
              </div>

              {/* Attach Existing Indexed Document */}
              <div className="rounded-xl border border-[#E2E6ED] bg-[#F8FAFC] p-4">
                <h4 className="text-xs font-bold text-[#172033] mb-3">
                  Attach Documents from Local Library:
                </h4>
                <div className="flex flex-wrap gap-2">
                  {documents.data?.map((doc) => {
                    const isAlreadyAttached = activeRoom.materials.some(
                      (m) => m.document_id === doc.document_id,
                    )
                    if (isAlreadyAttached) return null
                    return (
                      <button
                        key={doc.document_id}
                        type="button"
                        onClick={() =>
                          addMaterialToRoom(
                            activeRoom.id,
                            doc.document_id,
                            doc.filename,
                            doc.filename.toLowerCase().includes('syllabus')
                              ? 'syllabus'
                              : 'textbook',
                          )
                        }
                        className="inline-flex items-center gap-1.5 rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1 text-xs font-medium text-[#334155] hover:border-[#3156A5] hover:text-[#3156A5]"
                      >
                        <Plus size={12} />
                        <span className="truncate max-w-[200px]">{doc.filename}</span>
                      </button>
                    )
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* New Room Modal */}
      {showNewRoomModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4">
          <div className="w-full max-w-md rounded-2xl bg-white p-6 shadow-xl">
            <h3 className="text-base font-bold text-[#172033]">Create New Study Room</h3>
            <p className="mt-1 text-xs text-[#64748B]">
              Organize an offline study studio for a college subject or course.
            </p>

            <form onSubmit={handleCreateRoom} className="mt-4 space-y-4">
              <div>
                <label className="block text-xs font-semibold text-[#475569]">Subject Name</label>
                <input
                  type="text"
                  required
                  placeholder="e.g. Data Structures & Algorithms"
                  value={newRoomName}
                  onChange={(e) => setNewRoomName(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-[#E2E6ED] px-3 py-2 text-xs text-[#172033] outline-none focus:border-[#3156A5]"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-[#475569]">Course Code</label>
                <input
                  type="text"
                  placeholder="e.g. CS-301"
                  value={newRoomCode}
                  onChange={(e) => setNewRoomCode(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-[#E2E6ED] px-3 py-2 text-xs text-[#172033] outline-none focus:border-[#3156A5]"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-[#475569]">Theme Color</label>
                <div className="mt-1.5 flex gap-2">
                  {['emerald', 'indigo', 'amber', 'rose', 'sky'].map((color) => (
                    <button
                      key={color}
                      type="button"
                      onClick={() => setNewRoomColor(color)}
                      className={`h-6 w-6 rounded-full border-2 transition-transform ${
                        newRoomColor === color ? 'scale-110 border-[#172033]' : 'border-transparent'
                      } ${
                        color === 'emerald'
                          ? 'bg-emerald-500'
                          : color === 'indigo'
                          ? 'bg-indigo-500'
                          : color === 'amber'
                          ? 'bg-amber-500'
                          : color === 'rose'
                          ? 'bg-rose-500'
                          : 'bg-sky-500'
                      }`}
                    />
                  ))}
                </div>
              </div>

              <div>
                <label className="block text-xs font-semibold text-[#475569]">Description</label>
                <textarea
                  rows={2}
                  placeholder="e.g. Core semester course covering trees, graphs, and dynamic programming."
                  value={newRoomDesc}
                  onChange={(e) => setNewRoomDesc(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-[#E2E6ED] px-3 py-2 text-xs text-[#172033] outline-none focus:border-[#3156A5]"
                />
              </div>

              <div className="flex justify-end gap-2 pt-2">
                <Button
                  variant="ghost"
                  type="button"
                  onClick={() => setShowNewRoomModal(false)}
                  className="text-xs"
                >
                  Cancel
                </Button>
                <Button variant="primary" type="submit" className="text-xs">
                  Create Room
                </Button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  )
}
