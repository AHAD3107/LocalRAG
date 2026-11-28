export interface StudyQuestionItem {
  id: number
  question: string
  question_type: string
  source: string
  hint_or_answer: string
}

export interface SavedQuiz {
  id: string
  title: string
  topic: string
  target_document: string
  difficulty: string
  createdAt: number
  question_count: number
  questions: StudyQuestionItem[]
  supporting_citations: string[]
  raw_content?: string
}

const QUIZ_STORAGE_KEY = 'localrag_quiz_history_v1'

export function getSavedQuizzes(): SavedQuiz[] {
  try {
    const raw = localStorage.getItem(QUIZ_STORAGE_KEY)
    if (raw) {
      const parsed = JSON.parse(raw)
      if (Array.isArray(parsed)) return parsed
    }
  } catch {
    // ignore
  }
  return []
}

export function saveQuiz(quiz: Omit<SavedQuiz, 'id' | 'createdAt'>): SavedQuiz {
  const all = getSavedQuizzes()
  const newQuiz: SavedQuiz = {
    ...quiz,
    id: `quiz_${Date.now()}_${Math.random().toString(36).substring(2, 6)}`,
    createdAt: Date.now(),
  }
  const updated = [newQuiz, ...all]
  try {
    localStorage.setItem(QUIZ_STORAGE_KEY, JSON.stringify(updated))
  } catch {
    // ignore
  }
  return newQuiz
}

export function deleteSavedQuiz(id: string): SavedQuiz[] {
  const all = getSavedQuizzes().filter((q) => q.id !== id)
  try {
    localStorage.setItem(QUIZ_STORAGE_KEY, JSON.stringify(all))
  } catch {
    // ignore
  }
  return all
}

export function clearSavedQuizzes(): void {
  try {
    localStorage.removeItem(QUIZ_STORAGE_KEY)
  } catch {
    // ignore
  }
}
