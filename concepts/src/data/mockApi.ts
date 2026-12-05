import { actionFilms, comedyFilms } from './catalog'
import type { Film, Message, SearchResult, Target } from './types'

// Точка замены: каждая функция соответствует будущему вызову Python API.
// Сигнатуры не зависят от интерфейса, поэтому компоненты не нужно менять.

export const PAGE_SIZE = 6

export const examples = [
  'Французский боевик про угнанный истребитель',
  'Французские комедии после 2020 года',
]

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

export async function search(query: string): Promise<SearchResult> {
  await wait(700)
  const isComedy = /комед/i.test(query)
  return isComedy
    ? { id: crypto.randomUUID(), title: query, conditions: ['Комедия', 'Франция', 'С 2020 года'], films: comedyFilms }
    : { id: crypto.randomUUID(), title: query, conditions: ['Боевик', 'Франция'], story: 'про угнанный истребитель', films: actionFilms }
}

/** Возвращает следующую порцию тех же результатов в прежнем порядке. */
export async function loadMore(all: Film[], loaded: number): Promise<Film[]> {
  await wait(600)
  return all.slice(loaded, loaded + PAGE_SIZE)
}

export async function ask(
  question: string,
  target: Target,
  shown: Film[],
): Promise<Pick<Message, 'text' | 'source'>> {
  await wait(800)
  if (target.kind === 'film') {
    const film = shown.find((f) => f.id === target.id)
    if (film) {
      return { text: film.answer, source: { label: film.evidence.source, url: film.evidence.url } }
    }
  }
  const shortest = [...shown].sort((a, b) => a.durationMin - b.durationMin)[0]
  const first = shown[0]
  if (/корот|быстр|недолг/i.test(question) && shortest) {
    return {
      text: `Самый короткий из показанных — «${shortest.title}», ${shortest.durationMin} минут.`,
      source: { label: shortest.evidence.source, url: shortest.evidence.url },
    }
  }
  return {
    text: `Начать лучше с «${first.title}»: ${first.reason.toLowerCase()}. Остальные подходят слабее, причину вижу под каждым постером.`,
    source: { label: first.evidence.source, url: first.evidence.url },
  }
}

export async function refine(
  text: string,
  all: Film[],
): Promise<{ films: Film[]; note: string }> {
  await wait(700)
  if (/коротк|короче|до\s*100|быстр/i.test(text)) {
    const films = all.filter((f) => f.durationMin <= 100)
    return { films, note: `Оставил фильмы до 100 минут: ${films.length} из ${all.length}.` }
  }
  const films = [...all].sort((a, b) => b.rating - a.rating)
  return { films, note: 'Переставил подборку по оценке зрителей.' }
}
