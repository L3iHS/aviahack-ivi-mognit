import { useCallback, useMemo, useState } from 'react'
import * as api from '../data/mockApi'
import type { Film, Message, Mode, SearchResult, Target } from '../data/types'

type Status = 'idle' | 'loading' | 'ready'

export function useSession() {
  const [status, setStatus] = useState<Status>('idle')
  const [result, setResult] = useState<SearchResult | null>(null)
  const [all, setAll] = useState<Film[]>([])
  const [loaded, setLoaded] = useState(0)
  const [loadingMore, setLoadingMore] = useState(false)
  const [freshFrom, setFreshFrom] = useState(0)
  const [messages, setMessages] = useState<Message[]>([])
  const [thinking, setThinking] = useState(false)
  const [mode, setModeState] = useState<Mode>('search')
  const [target, setTarget] = useState<Target>({ kind: 'selection' })
  const [detailId, setDetailId] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [runId, setRunId] = useState(0)

  const shown = useMemo(() => all.slice(0, loaded), [all, loaded])
  const hasMore = loaded < all.length
  const detail = shown.find((f) => f.id === detailId) ?? null
  const targetFilm =
    target.kind === 'film' ? (shown.find((f) => f.id === target.id) ?? null) : null

  const push = (m: Omit<Message, 'id'>) =>
    setMessages((prev) => [...prev, { ...m, id: crypto.randomUUID() }])

  const runSearch = useCallback(async (query: string) => {
    setStatus('loading')
    setDetailId(null)
    setNotice(null)
    const res = await api.search(query)
    setResult(res)
    setAll(res.films)
    setLoaded(Math.min(api.PAGE_SIZE, res.films.length))
    setFreshFrom(0)
    setRunId((n) => n + 1)
    setMessages([])
    setTarget({ kind: 'selection' })
    setModeState('ask')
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

  const setMode = (m: Mode) => {
    setModeState(m)
    if (m !== 'ask') setTarget({ kind: 'selection' })
  }

  const askAbout = (filmId: string | null) => {
    setTarget(filmId ? { kind: 'film', id: filmId } : { kind: 'selection' })
    setModeState('ask')
  }

  const submit = useCallback(
    async (text: string) => {
      const value = text.trim()
      if (!value) return
      if (mode === 'search' || status !== 'ready') {
        await runSearch(value)
        return
      }
      const scope =
        mode === 'refine'
          ? 'Уточнение подборки'
          : targetFilm
            ? `О фильме «${targetFilm.title}»`
            : 'О подборке'
      push({ role: 'user', text: value, scope })
      setThinking(true)
      if (mode === 'refine') {
        const { films, note } = await api.refine(value, all)
        setAll(films)
        setLoaded(Math.min(api.PAGE_SIZE, films.length))
        setFreshFrom(0)
        setRunId((n) => n + 1)
        setNotice(note)
        push({ role: 'agent', text: note })
      } else {
        const answer = await api.ask(value, target, shown)
        push({ role: 'agent', ...answer })
      }
      setThinking(false)
      setModeState('ask')
    },
    [mode, status, runSearch, targetFilm, all, target, shown],
  )

  return {
    status, result, shown, total: all.length, hasMore, loadingMore, freshFrom, runId,
    messages, thinking, mode, setMode, target, targetFilm, askAbout,
    detail, openDetail: setDetailId, notice, submit, showMore,
  }
}

export type Session = ReturnType<typeof useSession>
