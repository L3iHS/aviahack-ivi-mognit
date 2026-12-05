import type { Film } from '../data/types'
import { HoverPoster } from './HoverPoster'

type Props = {
  film: Film
  index: number
  onOpen: (id: string) => void
  className?: string
  active?: boolean
}

export function PosterCell({ film, index, onOpen, className = '', active }: Props) {
  return (
    <article className={`relative flex animate-rise flex-col gap-3 has-[[data-open=true]]:z-30 ${className}`} style={{ animationDelay: `${Math.min(index, 8) * 60}ms` }}>
      <HoverPoster film={film} onOpen={onOpen} active={active} />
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
