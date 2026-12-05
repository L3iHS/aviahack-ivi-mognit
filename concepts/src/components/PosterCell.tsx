import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { Film } from '../data/types'
import { Poster } from './FilmCard'
import { useReview } from './Review'

type Geo = { left: number; top: number; w: number; h: number; pl: number; pt: number; side: 'right' | 'left'; pw: number; ph: number }

const MARGIN = 16
const PAD = 12
const GAP = 16
const TOP_SAFE = 150
const HOVER_DELAY = 220
const EASE = 'cubic-bezier(0.2, 0.8, 0.2, 1)'

function measure(el: HTMLElement, slide: boolean): Geo {
  const p = el.getBoundingClientRect()
  const vw = window.innerWidth
  const vh = window.innerHeight
  const inset = slide ? PAD : 0
  const w = Math.min(Math.max(p.width * 2.4, 340), 460, vw - MARGIN * 2)
  const h = Math.max(p.height + inset * 2, 320)
  let side: 'right' | 'left' = 'right'
  let left = p.left
  if (left + w + MARGIN > vw) {
    side = 'left'
    left = Math.max(MARGIN, p.right - w)
  }
  let top = p.top
  if (top + h + MARGIN > vh) top = vh - MARGIN - h
  top = Math.max(top, p.top - (h - p.height))
  top = Math.max(top, Math.min(TOP_SAFE, p.top))
  const pl = slide ? (side === 'right' ? PAD : w - p.width - PAD) : p.left - left
  const pt = slide ? PAD : p.top - top
  return { left: left - p.left, top: top - p.top, w, h, pl, pt, side, pw: p.width, ph: p.height }
}

type Props = {
  film: Film
  index: number
  onOpen: (id: string) => void
  className?: string
  active?: boolean
}

export function PosterCell({ film, index, onOpen, className = '', active }: Props) {
  const { peek } = useReview()
  const slide = peek === 'slide'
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
      setGeo(measure(box.current, slide))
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
  const move = `${slide ? 380 : 340}ms ${EASE}`
  const inset = slide ? PAD : 0
  const textLeft = geo ? (geo.side === 'right' ? inset + geo.pw + GAP : GAP) : 0
  const textWidth = geo ? geo.w - geo.pw - inset - GAP * 2 : 0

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
          className={`block w-full rounded-xl text-left ${active ? 'ring-2 ring-accent ring-offset-4 ring-offset-bg' : ''}`}
        >
          <Poster film={film} />
        </button>
        {geo && (
          <div
            ref={card}
            aria-hidden="true"
            onClick={() => onOpen(film.id)}
            className="absolute z-40 cursor-pointer overflow-hidden rounded-2xl border border-white/10 bg-surface shadow-[0_24px_60px_-12px_rgb(0_0_0/0.85)]"
            style={{
              left: open ? geo.left : 0,
              top: open ? geo.top : 0,
              width: open ? geo.w : geo.pw,
              height: open ? geo.h : geo.ph,
              transition: `left ${move}, top ${move}, width ${move}, height ${move}`,
            }}
          >
            <div
              className="absolute"
              style={{
                width: geo.pw,
                height: geo.ph,
                left: open ? geo.pl : 0,
                top: open ? geo.pt : 0,
                transition: `left ${move}, top ${move}`,
              }}
            >
              <img src={film.poster} alt="" className={`h-full w-full object-cover ${slide ? 'rounded-xl' : ''}`} />
            </div>
            <div
              className="absolute flex flex-col justify-center gap-2 py-4"
              style={{
                left: textLeft,
                width: textWidth,
                top: 0,
                bottom: 0,
                opacity: open ? 1 : 0,
                transition: `opacity 220ms ease ${open ? '140ms' : '0ms'}`,
              }}
            >
              <h3 className="font-display text-lg font-semibold leading-snug text-balance">{film.title}</h3>
              <p className="text-sm text-muted">
                {film.year} · {film.kind} · {film.durationMin} мин
              </p>
              <p className="text-base font-medium leading-snug text-pretty">{film.reason}</p>
              <p className="text-sm leading-snug text-muted text-pretty">{film.evidence.fact}</p>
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
