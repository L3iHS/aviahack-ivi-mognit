import { useState } from 'react'
import type { Film } from '../data/types'

type Props = {
  film: Film
  index: number
  onOpen: (id: string) => void
  onAsk?: (id: string) => void
  className?: string
  titleClass?: string
  active?: boolean
}

export function Poster({ film, className = '' }: { film: Film; className?: string }) {
  const [failed, setFailed] = useState(false)
  return (
    <div className={`relative aspect-[2/3] overflow-hidden rounded-xl bg-raised ${className}`}>
      {failed ? (
        <div className="flex h-full items-center justify-center p-3 text-center font-display text-base text-muted">
          {film.title}
        </div>
      ) : (
        <img
          src={film.poster}
          alt={`Постер: ${film.title}`}
          loading="lazy"
          onError={() => setFailed(true)}
          className="h-full w-full object-cover"
        />
      )}
    </div>
  )
}

export function FilmCard({ film, index, onOpen, onAsk, className = '', titleClass = 'text-lg', active }: Props) {
  return (
    <article
      className={`group flex animate-rise flex-col gap-3 ${className}`}
      style={{ animationDelay: `${Math.min(index, 8) * 70}ms` }}
    >
      <button
        type="button"
        onClick={() => onOpen(film.id)}
        aria-label={`${film.title}: почему подходит`}
        className={`rounded-xl text-left transition duration-300 group-hover:-translate-y-1 group-hover:shadow-[0_18px_40px_-14px_rgb(0_0_0/0.8)] ${active ? 'ring-2 ring-accent ring-offset-4 ring-offset-bg' : ''}`}
      >
        <Poster film={film} />
      </button>
      <div className="flex flex-col gap-1.5">
        <h3 className={`font-semibold leading-snug text-balance ${titleClass}`}>{film.title}</h3>
        <p className="text-sm text-muted">
          {film.year} · {film.kind} · {film.durationMin} мин
        </p>
        <p className="text-base leading-snug text-pretty">{film.reason}</p>
        <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1">
          <button
            type="button"
            onClick={() => onOpen(film.id)}
            className="py-1 text-sm font-medium text-accent underline-offset-4 hover:underline"
          >
            Почему подходит
          </button>
          {onAsk && (
            <button
              type="button"
              onClick={() => onAsk(film.id)}
              className="py-1 text-sm font-medium text-muted underline-offset-4 hover:text-fg hover:underline"
            >
              Спросить
            </button>
          )}
        </div>
      </div>
    </article>
  )
}

export function SkeletonCards({ count = 6, className = '' }: { count?: number; className?: string }) {
  return (
    <div className={className} aria-hidden="true">
      {Array.from({ length: count }).map((_, i) => (
        <div key={i} className="flex animate-shimmer flex-col gap-3" style={{ animationDelay: `${i * 90}ms` }}>
          <div className="aspect-[2/3] rounded-xl bg-raised" />
          <div className="h-5 w-3/4 rounded bg-raised" />
          <div className="h-4 w-full rounded bg-raised" />
        </div>
      ))}
    </div>
  )
}
