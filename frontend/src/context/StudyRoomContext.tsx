import { createContext, useContext, useEffect, useState, type PropsWithChildren } from 'react'

export type MaterialCategory = 'syllabus' | 'textbook' | 'notes' | 'exam'

export interface RoomMaterial {
  document_id: string
  filename: string
  category: MaterialCategory
  addedAt: number
}

export type TopicStatus = 'to_study' | 'in_progress' | 'mastered'

export interface SyllabusTopic {
  id: string
  title: string
  status: TopicStatus
}

export interface SyllabusUnit {
  id: string
  unit_number: number
  title: string
  status: TopicStatus
  topics: SyllabusTopic[]
}

export interface TutorMessage {
  id: string
  role: 'student' | 'tutor'
  content: string
  persona?: string
  citations?: string[]
}

export interface StudyRoom {
  id: string
  name: string
  code: string
  description: string
  color: string
  createdAt: number
  updatedAt: number
  materials: RoomMaterial[]
  units: SyllabusUnit[]
  tutorMessages: TutorMessage[]
}

interface StudyRoomContextType {
  rooms: StudyRoom[]
  activeRoomId: string
  activeRoom: StudyRoom | undefined
  createRoom: (name: string, code?: string, description?: string, color?: string) => string
  switchRoom: (id: string) => void
  updateRoom: (id: string, updates: Partial<StudyRoom>) => void
  deleteRoom: (id: string) => void
  addMaterialToRoom: (roomId: string, docId: string, filename: string, category: MaterialCategory) => void
  removeMaterialFromRoom: (roomId: string, docId: string) => void
  setRoomUnits: (roomId: string, units: SyllabusUnit[]) => void
  updateUnitStatus: (roomId: string, unitId: string, status: TopicStatus) => void
  toggleTopicStatus: (roomId: string, unitId: string, topicId: string) => void
  addTutorMessage: (roomId: string, message: Omit<TutorMessage, 'id'>) => void
  clearTutorChat: (roomId: string) => void
}

const STORAGE_KEY = 'localrag_study_rooms_v1'
const ACTIVE_ROOM_KEY = 'localrag_active_room_id_v1'

const StudyRoomContext = createContext<StudyRoomContextType | undefined>(undefined)

function createDefaultRoom(): StudyRoom {
  const now = Date.now()
  return {
    id: 'room_eia_default',
    name: 'Environmental Impact Assessment',
    code: 'EIA-401',
    description: 'Comprehensive college course on EIA stages, screening, scoping, and Environmental Management Plans.',
    color: 'emerald',
    createdAt: now,
    updatedAt: now,
    materials: [
      {
        document_id: 'Unit_1_OE_-_EIA_-_LMS.pdf',
        filename: 'Unit_1_OE_-_EIA_-_LMS.pdf',
        category: 'syllabus',
        addedAt: now,
      },
      {
        document_id: 'Unit_2_OE_-_EIA_-_LMS.pdf',
        filename: 'Unit_2_OE_-_EIA_-_LMS.pdf',
        category: 'textbook',
        addedAt: now,
      },
    ],
    units: [
      {
        id: 'u1',
        unit_number: 1,
        title: 'Unit 1: Introduction to Environmental Protection & Assessment',
        status: 'mastered',
        topics: [
          { id: 't1_1', title: 'Need for environmental protection and sustainable development', status: 'mastered' },
          { id: 't1_2', title: 'Historical evolution and objectives of EIA', status: 'mastered' },
          { id: 't1_3', title: 'Legal framework and national policies', status: 'in_progress' },
        ],
      },
      {
        id: 'u2',
        unit_number: 2,
        title: 'Unit 2: Sequential Stages of the EIA Process',
        status: 'in_progress',
        topics: [
          { id: 't2_1', title: 'Project Screening and categorization', status: 'mastered' },
          { id: 't2_2', title: 'Scoping process and Terms of Reference (ToR)', status: 'in_progress' },
          { id: 't2_3', title: 'Baseline environmental data collection & public consultation', status: 'to_study' },
          { id: 't2_4', title: 'Impact prediction, mitigation, and monitoring', status: 'to_study' },
        ],
      },
      {
        id: 'u3',
        unit_number: 3,
        title: 'Unit 3: Environmental Management Plan (EMP) & Review',
        status: 'to_study',
        topics: [
          { id: 't3_1', title: 'Formulation of EMP and mitigation measures', status: 'to_study' },
          { id: 't3_2', title: 'Post-project environmental audit and compliance', status: 'to_study' },
        ],
      },
    ],
    tutorMessages: [
      {
        id: 'm1',
        role: 'tutor',
        content:
          "Welcome to your Environmental Impact Assessment Study Room! I am your offline AI tutor. Ask me to explain difficult concepts with analogies, guide you through syllabus units, or quiz your understanding before exams.",
        persona: 'socratic',
      },
    ],
  }
}

export function StudyRoomProvider({ children }: PropsWithChildren) {
  const [rooms, setRooms] = useState<StudyRoom[]>(() => {
    try {
      const stored = localStorage.getItem(STORAGE_KEY)
      if (stored) {
        const parsed = JSON.parse(stored)
        if (Array.isArray(parsed) && parsed.length > 0) return parsed
      }
    } catch {
      // ignore
    }
    return [createDefaultRoom()]
  })

  const [activeRoomId, setActiveRoomId] = useState<string>(() => {
    try {
      const stored = localStorage.getItem(ACTIVE_ROOM_KEY)
      if (stored && rooms.some((r) => r.id === stored)) return stored
    } catch {
      // ignore
    }
    return rooms[0]?.id || 'room_eia_default'
  })

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(rooms))
    } catch {
      // ignore
    }
  }, [rooms])

  useEffect(() => {
    try {
      if (activeRoomId) localStorage.setItem(ACTIVE_ROOM_KEY, activeRoomId)
    } catch {
      // ignore
    }
  }, [activeRoomId])

  const activeRoom = rooms.find((r) => r.id === activeRoomId) || rooms[0]

  const createRoom = (
    name: string,
    code: string = 'CRS-101',
    description: string = '',
    color: string = 'blue',
  ) => {
    const now = Date.now()
    const newRoom: StudyRoom = {
      id: `room_${now}_${Math.random().toString(36).substring(2, 6)}`,
      name: name.trim() || 'New Subject Room',
      code: code.trim() || 'CRS-101',
      description: description.trim(),
      color,
      createdAt: now,
      updatedAt: now,
      materials: [],
      units: [],
      tutorMessages: [
        {
          id: `tutor_init_${now}`,
          role: 'tutor',
          content: `Welcome to ${name}! Upload your syllabus, books, or notes to get started with offline mentoring.`,
          persona: 'socratic',
        },
      ],
    }
    setRooms((prev) => [newRoom, ...prev])
    setActiveRoomId(newRoom.id)
    return newRoom.id
  }

  const switchRoom = (id: string) => {
    if (rooms.some((r) => r.id === id)) {
      setActiveRoomId(id)
    }
  }

  const updateRoom = (id: string, updates: Partial<StudyRoom>) => {
    setRooms((prev) =>
      prev.map((r) => (r.id === id ? { ...r, ...updates, updatedAt: Date.now() } : r)),
    )
  }

  const deleteRoom = (id: string) => {
    setRooms((prev) => {
      const filtered = prev.filter((r) => r.id !== id)
      if (filtered.length === 0) {
        const fresh = createDefaultRoom()
        setActiveRoomId(fresh.id)
        return [fresh]
      }
      if (activeRoomId === id) {
        setActiveRoomId(filtered[0].id)
      }
      return filtered
    })
  }

  const addMaterialToRoom = (
    roomId: string,
    docId: string,
    filename: string,
    category: MaterialCategory,
  ) => {
    setRooms((prev) =>
      prev.map((r) => {
        if (r.id !== roomId) return r
        if (r.materials.some((m) => m.document_id === docId || m.filename === filename)) return r
        return {
          ...r,
          materials: [
            ...r.materials,
            { document_id: docId, filename, category, addedAt: Date.now() },
          ],
          updatedAt: Date.now(),
        }
      }),
    )
  }

  const removeMaterialFromRoom = (roomId: string, docId: string) => {
    setRooms((prev) =>
      prev.map((r) => {
        if (r.id !== roomId) return r
        return {
          ...r,
          materials: r.materials.filter((m) => m.document_id !== docId),
          updatedAt: Date.now(),
        }
      }),
    )
  }

  const setRoomUnits = (roomId: string, units: SyllabusUnit[]) => {
    setRooms((prev) =>
      prev.map((r) => (r.id === roomId ? { ...r, units, updatedAt: Date.now() } : r)),
    )
  }

  const updateUnitStatus = (roomId: string, unitId: string, status: TopicStatus) => {
    setRooms((prev) =>
      prev.map((r) => {
        if (r.id !== roomId) return r
        return {
          ...r,
          units: r.units.map((u) => {
            if (u.id !== unitId) return u
            return {
              ...u,
              status,
              topics: u.topics.map((t) => ({ ...t, status })),
            }
          }),
          updatedAt: Date.now(),
        }
      }),
    )
  }

  const toggleTopicStatus = (roomId: string, unitId: string, topicId: string) => {
    setRooms((prev) =>
      prev.map((r) => {
        if (r.id !== roomId) return r
        return {
          ...r,
          units: r.units.map((u) => {
            if (u.id !== unitId) return u
            const nextTopics = u.topics.map((t) => {
              if (t.id !== topicId) return t
              const nextStatus: TopicStatus =
                t.status === 'to_study'
                  ? 'in_progress'
                  : t.status === 'in_progress'
                  ? 'mastered'
                  : 'to_study'
              return { ...t, status: nextStatus }
            })
            // If all mastered, unit is mastered
            const allMastered = nextTopics.every((t) => t.status === 'mastered')
            const anyInProgress = nextTopics.some((t) => t.status === 'in_progress')
            const unitStatus: TopicStatus = allMastered
              ? 'mastered'
              : anyInProgress
              ? 'in_progress'
              : 'to_study'
            return { ...u, status: unitStatus, topics: nextTopics }
          }),
          updatedAt: Date.now(),
        }
      }),
    )
  }

  const addTutorMessage = (roomId: string, message: Omit<TutorMessage, 'id'>) => {
    const newMsg: TutorMessage = {
      ...message,
      id: `tut_${Date.now()}_${Math.random().toString(36).substring(2, 6)}`,
    }
    setRooms((prev) =>
      prev.map((r) => {
        if (r.id !== roomId) return r
        return {
          ...r,
          tutorMessages: [...r.tutorMessages, newMsg],
          updatedAt: Date.now(),
        }
      }),
    )
  }

  const clearTutorChat = (roomId: string) => {
    setRooms((prev) =>
      prev.map((r) => {
        if (r.id !== roomId) return r
        return {
          ...r,
          tutorMessages: [],
          updatedAt: Date.now(),
        }
      }),
    )
  }

  return (
    <StudyRoomContext.Provider
      value={{
        rooms,
        activeRoomId,
        activeRoom,
        createRoom,
        switchRoom,
        updateRoom,
        deleteRoom,
        addMaterialToRoom,
        removeMaterialFromRoom,
        setRoomUnits,
        updateUnitStatus,
        toggleTopicStatus,
        addTutorMessage,
        clearTutorChat,
      }}
    >
      {children}
    </StudyRoomContext.Provider>
  )
}

export function useStudyRoom() {
  const context = useContext(StudyRoomContext)
  if (!context) {
    throw new Error('useStudyRoom must be used within a StudyRoomProvider')
  }
  return context
}
