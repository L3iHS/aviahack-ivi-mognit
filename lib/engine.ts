'use client'

import { useCallback, useEffect, useReducer, useRef, useState } from 'react'
import {
  applyMoodAnswer,
  buildCheck,
  buildSearch,
  LONG_TITLE,
  normalize,
  type Collection,
  type Film,
} from './data'

export type Target = 'new' | 'agent'

export interface Message {
  id: string
  role: 'user' | 'agent' | 'system'
  text: string
  scope: string
  suggestSearch?: string
}

export interface SeanceState {
  collections: Record<string, Collection>
  activeId: string | null
  messages: Message[]
  seq: number
  longTitle: boolean
}

type Action =
  | { type: 'reset' }
  | { type: 'longTitle'; value: boolean }
  | { type: 'search'; text: string }
  | { type: 'reply'; text: string }
  | { type: 'answer'; option: string }
  | { type: 'skip' }
  | { type: 'back' }
  | { type: 'more' }

const initial: SeanceState = { collections: {}, activeId: null, messages: [], seq: 1, longTitle: false }

function pushMsg(state: SeanceState, m: Omit<Message, 'id'>): SeanceState {
  return { ...state, messages: [...state.messages, { ...m, id: `m${state.messages.length + 1}` }] }
}

function reducer(state: SeanceState, action: Action): SeanceState {
  switch (action.type) {
    case 'reset':
      return { ...initial, longTitle: state.longTitle }
    case 'longTitle': {
      return { ...state, longTitle: action.value }
    }
    case 'search': {
      const id = `c${state.seq}`
      const base = buildSearch(id, action.text, state.longTitle)
      const c: Collection = { ...base, scope: id, parentId: state.activeId }
      let next: SeanceState = {
        ...state,
        seq: state.seq + 1,
        collections: { ...state.collections, [id]: c },
        activeId: id,
      }
      next = pushMsg(next, {
        role: 'system',
        scope: id,
        text:
          c.kind === 'empty'
            ? `Новый поиск «${action.text}»: ничего не найдено`
            : `Новый поиск «${action.text}»: подборка готова`,
      })
      if (c.question) {
        next = pushMsg(next, { role: 'agent', scope: id, text: c.question.text })
      }
      return next
    }
    case 'reply': {
      const active = state.activeId ? state.collections[state.activeId] : null
      if (!active) return state
      let next = pushMsg(state, { role: 'user', scope: active.scope, text: action.text })
      const n = normalize(action.text)
      if (active.kind === 'mood') {
        const option = n.includes('выдохн') || n.includes('спокой') ? 'calm' : n.includes('отпразд') ? 'party' : null
        if (option && active.answer !== option) {
          return applyAnswer(next, active, option)
        }
      }
      if ((active.kind === 'quote' || active.kind === 'check') && n.includes('брат')) {
        const parent = active.kind === 'check' && active.parentId ? state.collections[active.parentId] : active
        const id = `c${state.seq}`
        const base = buildCheck(id, action.text)
        const c: Collection = { ...base, scope: parent.scope, parentId: parent.id }
        next = {
          ...next,
          seq: state.seq + 1,
          collections: { ...next.collections, [id]: c },
          activeId: id,
        }
        return pushMsg(next, {
          role: 'agent',
          scope: parent.scope,
          text: 'Проверил в «Брате» (1997): реплика из подборки звучит на 00:14:52 — это тот же фильм.',
        })
      }
      return pushMsg(next, {
        role: 'agent',
        scope: active.scope,
        text: `Не вижу, как применить «${action.text}» к этой подборке. Если это другой запрос, запустите его как новый поиск.`,
        suggestSearch: action.text,
      })
    }
    case 'answer': {
      const active = state.activeId ? state.collections[state.activeId] : null
      if (!active || active.kind !== 'mood') return state
      const label = active.question?.options.find((o) => o.id === action.option)?.label ?? action.option
      return applyAnswer(pushMsg(state, { role: 'user', scope: active.scope, text: label }), active, action.option)
    }
    case 'skip': {
      const active = state.activeId ? state.collections[state.activeId] : null
      if (!active || active.answer) return state
      return {
        ...pushMsg(state, { role: 'system', scope: active.scope, text: 'Вопрос пропущен — подборка осталась прежней' }),
        collections: { ...state.collections, [active.id]: { ...active, answer: 'skipped' } },
      }
    }
    case 'back': {
      const active = state.activeId ? state.collections[state.activeId] : null
      if (!active?.parentId) return state
      return { ...state, activeId: active.parentId }
    }
    case 'more': {
      const active = state.activeId ? state.collections[state.activeId] : null
      if (!active) return state
      return {
        ...state,
        collections: { ...state.collections, [active.id]: { ...active, shown: Math.min(active.pool.length, active.shown + 3) } },
      }
    }
  }
}

function applyAnswer(state: SeanceState, active: Collection, option: string): SeanceState {
  if (option !== 'calm' && option !== 'party') return state
  const updated = applyMoodAnswer(active, option)
  return pushMsg(
    { ...state, collections: { ...state.collections, [active.id]: updated } },
    {
      role: 'agent',
      scope: active.scope,
      text:
        option === 'calm'
          ? 'Понял: оставил спокойные фильмы и поднял их наверх.'
          : 'Понял: оставил весёлые фильмы и поднял их наверх.',
    },
  )
}

export function visibleFilms(c: Collection, longTitle = false): Film[] {
  const all = [...c.films, ...c.pool.slice(0, c.shown)]
  return longTitle && all.length ? all.map((f, i) => (i === 0 ? { ...f, title: LONG_TITLE } : f)) : all
}

export function useSeance() {
  const [state, dispatch] = useReducer(reducer, initial)
  const [loading, setLoading] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const active = state.activeId ? state.collections[state.activeId] : null

  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current)
    },
    [],
  )

  const loadMore = useCallback(() => {
    if (loading) return
    setLoading(true)
    timer.current = setTimeout(() => {
      dispatch({ type: 'more' })
      setLoading(false)
    }, 450)
  }, [loading])

  const submit = useCallback((text: string, target: Target) => {
    const t = text.trim()
    if (!t) return
    dispatch(target === 'new' ? { type: 'search', text: t } : { type: 'reply', text: t })
  }, [])

  return {
    state,
    active,
    loading,
    dispatch,
    submit,
    loadMore,
    parent: active?.parentId ? state.collections[active.parentId] : null,
    messages: active ? state.messages.filter((m) => m.scope === active.scope) : [],
    hasMore: active ? active.shown < active.pool.length : false,
  }
}

export type Seance = ReturnType<typeof useSeance>
