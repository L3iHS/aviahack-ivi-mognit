import type { Film } from '../data/types'
import { Poster } from './FilmCard'

type Props = {
  film: Film
  rank: 0 | 1 | 2
  onOpen: (id: string) => void
  active?: boolean
  className?: string
}

/** Карточка верхней тройки: крупный постер, под ним название, год и фраза о совпадении. */
export function TopCard({ film, rank, onOpen, active, className = '' }: Props) {
  const lead = rank === 0
  return (
    <article className={`flex min-w-0 animate-rise flex-col gap-3 ${className}`} style={{ animationDelay: `${rank * 70}ms` }}>
      <button
        type="button"
        onClick={() => onOpen(film.id)}
        aria-label={`${film.title}: подробности`}
        className={`block w-full rounded-xl text-left transition duration-300 hover:-translate-y-1 ${active ? 'ring-2 ring-white/50 ring-offset-4 ring-offset-bg' : ''}`}
      >
        <Poster film={film} />
      </button>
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
