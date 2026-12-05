export type Film = {
  id: string
  title: string
  year: number
  kind: 'Фильм' | 'Сериал'
  durationMin: number
  rating: number
  poster: string
  /** Короткая причина рядом с постером. */
  reason: string
  /** Подтверждающая деталь с источником. */
  evidence: { fact: string; quote: string; source: string; url: string }
  /** Ответ агента на вопрос именно об этом фильме. */
  answer: string
}

export type SearchResult = {
  id: string
  title: string
  conditions: string[]
  /** Деталь запроса про историю фильма: показывается одной фразой, не плашкой. */
  story?: string
  films: Film[]
}

export type Mode = 'search' | 'ask' | 'refine'

export type Target = { kind: 'selection' } | { kind: 'film'; id: string }

export type Message = {
  id: string
  role: 'user' | 'agent'
  text: string
  scope?: string
  source?: { label: string; url: string }
}
