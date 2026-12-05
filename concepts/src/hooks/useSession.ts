import { useCallback, useMemo, useState } from 'react'
import * as api from '../data/mockApi'
import type { Film, Message, SearchResult } from '../data/types'

type Status = 'idle' | 'loading' | 'ready'

const REFINE = /коротк|короче|до\s*100|быстр|оценк|рейтинг/i

export function useSession() {
  const [status, setStatus] = useState<Status>('idle')
  const [result, setResult] = useState<SearchResult | null>(null)
  const [all, setAll] = useState<Film[]>([])
  const [loaded, setLoaded] = useState(0)
  const [loadingMore, setLoadingMore] = useState(false)
  const [freshFrom, setFreshFrom] = useState(0)
  const [messages, setMessages] = useState<Message[]>([])
  const [thinking, setThinking] = useState(false)
  const [detailId, setDetailId] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [runId, setRunId] = useState(0)

  const shown = useMemo(() => all.slice(0, loaded), [all, loaded])
  const hasMore = loaded < all.length
  const detail = shown.find((f) => f.id === detailId) ?? null

  const push = (m: Omit<Message, 'id'>) =>
    setMessages((prev) => [...prev, { ...m, id: crypto.randomUUID() }])

  const search = useCallback(async (query: string) => {
    const value = query.trim()
    if (!value) return
    setStatus('loading')
    setDetailId(null)
    setNotice(null)
    const res = await api.search(value)
    setResult(res)
    setAll(res.films)
    setLoaded(Math.min(api.PAGE_SIZE, res.films.length))
    setFreshFrom(0)
    setRunId((n) => n + 1)
    setMessages([])
    setStatus('ready')
  }, [])

  const showMore = useCallback(async () => {
    if (loadingMore) return
    setLoadingMore(true)
    const next = await api.loadMore(all, loaded)
    setFreshFrom(loaded)
    setLoaded((n) => n + next.length)
    setLoadingMore(false)
  }, [all, loaded, loadingMore])

  /** Один вход для вопросов: контекст задаёт место, откуда открыто поле, а не переключатель. */
  const ask = useCallback(
    async (text: string, filmId: string | null) => {
      const value = text.trim()
      if (!value) return
      const film = filmId ? (shown.find((f) => f.id === filmId) ?? null) : null
      const refine = !film && REFINE.test(value)
      push({
        role: 'user',
        text: value,
        scope: film ? `О фильме «${film.title}»` : refine ? 'Уточнение подборки' : 'О подборке',
      })
      setThinking(true)
      if (refine) {
        const { films, note } = await api.refine(value, all)
        setAll(films)
        setLoaded(Math.min(api.PAGE_SIZE, films.length))
        setFreshFrom(0)
        setNotice(note)
        push({ role: 'agent', text: note })
      } else {
        const answer = await api.ask(
          value,
          film ? { kind: 'film', id: film.id } : { kind: 'selection' },
          shown,
        )
        push({ role: 'agent', ...answer })
      }
      setThinking(false)
    },
    [all, shown],
  )

  return {
    status, result, shown, total: all.length, hasMore, loadingMore, freshFrom, runId,
    messages, thinking, detail, openDetail: setDetailId, notice, search, ask, showMore,
  }
}

export type Session = ReturnType<typeof useSession>
