import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { Film } from '../data/types'
import { Poster } from './FilmCard'

type Geo = { left: number; top: number; w: number; h: number; pw: number; ph: number }

const MARGIN = 16
const PAD = 12
const ACTION_H = 36
const ACTION_GAP = 8
const TEXT_W = 260
const TOP_SAFE = 150
const HOVER_DELAY = 220
const EASE = 'cubic-bezier(0.2, 0.8, 0.2, 1)'
const RADIUS_POSTER = 12
const RADIUS_PANEL = 20

/**
 * Панель растёт из миниатюры. Постер внутри всегда стоит в левом верхнем углу,
 * а у краёв окна сдвигается и подстраивается вся панель.
 */
function measure(el: HTMLElement): Geo {
  const p = el.getBoundingClientRect()
  const vw = window.innerWidth
  const vh = window.innerHeight
  const w = Math.min(p.width + PAD * 3 + TEXT_W, vw - MARGIN * 2)
  const h = p.height + PAD * 2 + ACTION_GAP + ACTION_H
  const left = Math.min(Math.max(p.left - PAD, MARGIN), vw - MARGIN - w)
  let top = Math.min(p.top - PAD, vh - MARGIN - h)
  top = Math.max(top, Math.min(TOP_SAFE, p.top - PAD))
  return { left: left - p.left, top: top - p.top, w, h, pw: p.width, ph: p.height }
}

type Props = {
  film: Film
  index: number
  onOpen: (id: string) => void
  className?: string
  active?: boolean
}

export function PosterCell({ film, index, onOpen, className = '', active }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const card = useRef<HTMLDivElement>(null)
  const timer = useRef<number | undefined>(undefined)
  const [geo, setGeo] = useState<Geo | null>(null)
  const [stage, setStage] = useState<1 | 2>(1)

  const close = () => {
    window.clearTimeout(timer.current)
    setGeo(null)
    setStage(1)
  }

  const schedule = (e: React.PointerEvent) => {
    if (e.pointerType !== 'mouse') return
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => {
      if (!box.current) return
      setStage(1)
      setGeo(measure(box.current))
    }, HOVER_DELAY)
  }

  useEffect(() => () => window.clearTimeout(timer.current), [])

  useLayoutEffect(() => {
    if (geo && stage === 1) {
      card.current?.getBoundingClientRect()
      setStage(2)
    }
  }, [geo, stage])

  const open = geo && stage === 2
  const move = `340ms ${EASE}`

  return (
    <article
      className={`relative flex animate-rise flex-col gap-3 ${geo ? 'z-30' : ''} ${className}`}
      style={{ animationDelay: `${Math.min(index, 8) * 60}ms` }}
      onPointerLeave={close}
    >
      <div ref={box} className="relative" onPointerEnter={schedule}>
        <button
          type="button"
          onClick={() => onOpen(film.id)}
          onBlur={close}
          aria-label={`${film.title}: подробности`}
          className={`block w-full rounded-xl text-left ${active ? 'ring-2 ring-white/50 ring-offset-4 ring-offset-bg' : ''}`}
        >
          <Poster film={film} />
        </button>
        {geo && (
          <div
            ref={card}
            onClick={() => onOpen(film.id)}
            className="absolute z-40 cursor-pointer overflow-hidden border border-white/10 bg-surface shadow-[0_24px_60px_-12px_rgb(0_0_0/0.85)]"
            style={{
              left: open ? geo.left : 0,
              top: open ? geo.top : 0,
              width: open ? geo.w : geo.pw,
              height: open ? geo.h : geo.ph,
              borderRadius: open ? RADIUS_PANEL : RADIUS_POSTER,
              transition: `left ${move}, top ${move}, width ${move}, height ${move}, border-radius ${move}`,
            }}
          >
            <div
              className="absolute"
              style={{
                width: geo.pw,
                height: geo.ph,
                left: open ? PAD : 0,
                top: open ? PAD : 0,
                transition: `left ${move}, top ${move}`,
              }}
            >
              <img src={film.poster} alt="" className="h-full w-full object-cover" style={{ borderRadius: RADIUS_POSTER }} />
            </div>
            <div
              className="absolute"
              style={{
                left: PAD,
                top: PAD + geo.ph + ACTION_GAP,
                width: geo.pw,
                height: ACTION_H,
                opacity: open ? 1 : 0,
                transition: `opacity 200ms ease ${open ? '160ms' : '0ms'}`,
              }}
            >
              <button
                type="button"
                tabIndex={-1}
                onClick={(e) => {
                  e.stopPropagation()
                  onOpen(film.id)
                }}
                className="h-full w-full rounded-full border border-white/10 bg-white/[0.08] text-sm font-medium transition hover:border-white/30 hover:bg-white/[0.12]"
              >
                Подробнее
              </button>
            </div>
            <div
              className="absolute flex flex-col gap-2 overflow-hidden"
              style={{
                left: PAD * 2 + geo.pw,
                right: PAD,
                top: PAD,
                bottom: PAD,
                opacity: open ? 1 : 0,
                transition: `opacity 220ms ease ${open ? '140ms' : '0ms'}`,
              }}
            >
              <h3 className="font-display text-lg font-semibold leading-snug text-balance">{film.title}</h3>
              <p className="text-sm text-muted">
                {film.year} · {film.kind} · {film.durationMin} мин
              </p>
              <p className="text-base leading-snug text-pretty">{film.reason}</p>
            </div>
          </div>
        )}
      </div>
      <div className="flex flex-col gap-1">
        <h3 className="text-base font-semibold leading-snug text-balance">{film.title}</h3>
        <p className="text-sm text-muted">
          {film.year} · {film.durationMin} мин
        </p>
        <p className="text-sm leading-snug text-pretty [@media(hover:hover)]:hidden">{film.reason}</p>
      </div>
    </article>
  )
}
