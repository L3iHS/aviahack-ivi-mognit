import { useLayoutEffect, useRef, useState } from 'react'
import type { Film } from '../data/types'
import { Poster } from './FilmCard'

const HOVER_DELAY_MS = 400
const EDGE = 12
const TOP_SAFE = 96

type Props = { film: Film; index: number; onOpen: (id: string) => void }

/** Постер афиши: при задержке курсора раскрывается поверх сетки, соседи не двигаются. */
export function PosterCell({ film, index, onOpen }: Props) {
  const [peek, setPeek] = useState(false)
  const [flip, setFlip] = useState(false)
  const [dy, setDy] = useState(0)
  const timer = useRef<number | undefined>(undefined)
  const cell = useRef<HTMLElement>(null)
  const card = useRef<HTMLDivElement>(null)

  const start = (e: React.PointerEvent) => {
    if (e.pointerType !== 'mouse' || !cell.current) return
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => {
      const r = cell.current!.getBoundingClientRect()
      setFlip(r.left + r.width * 2.2 > window.innerWidth - EDGE)
      setDy(0)
      setPeek(true)
    }, HOVER_DELAY_MS)
  }
  const stop = () => {
    window.clearTimeout(timer.current)
    setPeek(false)
  }

  useLayoutEffect(() => {
    if (!peek || !card.current) return
    const r = card.current.getBoundingClientRect()
    let shift = 0
    if (r.bottom > window.innerHeight - EDGE) shift = window.innerHeight - EDGE - r.bottom
    if (r.top + shift < TOP_SAFE) shift = TOP_SAFE - r.top
    if (shift !== 0) setDy(shift)
  }, [peek, flip])

  return (
    <article
      ref={cell}
      onPointerLeave={stop}
      className={`relative flex animate-rise flex-col gap-2 ${peek ? 'z-30' : ''}`}
      style={{ animationDelay: `${Math.min(index, 8) * 70}ms` }}
    >
      <button
        type="button"
        onClick={() => onOpen(film.id)}
        onPointerEnter={start}
        aria-label={`${film.title}: подробности`}
        className="rounded-xl text-left"
      >
        <Poster film={film} />
      </button>
      <div className="flex flex-col gap-1">
        <h3 className="text-lg font-semibold leading-snug text-balance">{film.title}</h3>
        <p className="text-sm text-muted">{film.year} · {film.durationMin} мин</p>
        <p className="text-base leading-snug text-pretty [@media(hover:hover)]:hidden">{film.reason}</p>
      </div>

      {peek && (
        <div
          ref={card}
          onClick={() => onOpen(film.id)}
          aria-hidden="true"
          style={{ top: dy }}
          className={`absolute flex w-[220%] animate-peek cursor-pointer items-start overflow-hidden rounded-2xl border border-line bg-surface shadow-[0_30px_70px_-20px_rgb(0_0_0/0.95)] ${flip ? 'right-0 flex-row-reverse' : 'left-0'}`}
        >
          <Poster film={film} className="w-[45.45%] shrink-0 rounded-none" />
          <div className="flex min-w-0 flex-1 flex-col gap-2 p-4">
            <h3 className="font-display text-base font-medium leading-snug text-balance">{film.title}</h3>
            <p className="text-sm text-muted">{film.year} · {film.kind} · {film.durationMin} мин</p>
            <p className="mt-1 text-sm text-accent">Почему подходит</p>
            <p className="text-base font-medium leading-snug text-pretty">{film.reason}</p>
            <p className="text-sm leading-snug text-muted text-pretty">{film.evidence.fact}</p>
            <p className="text-sm text-muted">Источник: {film.evidence.source}</p>
          </div>
        </div>
      )}
    </article>
  )
}
