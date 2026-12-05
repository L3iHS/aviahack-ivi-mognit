import type { Film } from '../data/types'
import { HoverPoster } from './HoverPoster'

type Props = {
  film: Film
  rank: 0 | 1 | 2
  onOpen: (id: string) => void
  active?: boolean
  className?: string
}

/** Карточка верхней тройки: постер с наведением, под ним название, год и фраза о совпадении. */
export function TopCard({ film, rank, onOpen, active, className = '' }: Props) {
  const lead = rank === 0
  return (
    <article className={`relative flex min-w-0 animate-rise flex-col gap-3 has-[[data-open=true]]:z-30 ${className}`} style={{ animationDelay: `${rank * 70}ms` }}>
      <HoverPoster film={film} onOpen={onOpen} active={active} />
      <div className="flex flex-col gap-1">
        {lead && <p className="text-sm font-medium text-accent">Лучшее совпадение</p>}
        <h3 className={`font-semibold leading-snug text-balance ${lead ? 'font-display text-xl sm:text-2xl' : 'text-base sm:text-lg'}`}>{film.title}</h3>
        <p className="text-sm text-muted">
          {film.year} · {film.kind}
        </p>
        <p className="text-sm leading-snug text-pretty sm:text-base">{film.reason}</p>
      </div>
    </article>
  )
}
