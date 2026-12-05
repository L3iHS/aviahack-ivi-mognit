import type { Film } from '../data/types'

type Props = {
  film: Film
  onOpen: (id: string) => void
  active?: boolean
  className?: string
}

/** Лучшее совпадение: широкий кадр фильма, текст поверх нижней затемнённой части. */
export function LeadCard({ film, onOpen, active, className = '' }: Props) {
  return (
    <article
      className={`group relative isolate min-h-[26rem] animate-rise overflow-hidden rounded-3xl bg-raised ${active ? 'ring-2 ring-white/50 ring-offset-4 ring-offset-bg' : ''} ${className}`}
    >
      <img
        src={film.poster}
        alt=""
        className="absolute inset-0 -z-10 h-full w-full object-cover object-[50%_30%] transition-transform duration-700 ease-out group-hover:scale-[1.03]"
      />
      <div aria-hidden="true" className="absolute inset-x-0 bottom-0 -z-10 h-[75%] bg-gradient-to-t from-black/90 via-black/60 to-transparent" />
      <button
        type="button"
        onClick={() => onOpen(film.id)}
        aria-label={`${film.title}: подробности`}
        className="absolute inset-0 rounded-3xl outline-none focus-visible:ring-2 focus-visible:ring-white/60 focus-visible:ring-inset"
      />
      <div className="pointer-events-none flex h-full min-h-[26rem] flex-col justify-end gap-2 p-5 sm:gap-3 sm:p-8">
        <p className="text-sm font-medium text-accent">Лучшее совпадение</p>
        <h3 className="max-w-[16ch] font-display text-3xl font-semibold leading-tight text-balance text-white sm:text-5xl">{film.title}</h3>
        <p className="text-sm text-white/75">
          {film.year} · {film.kind} · {film.durationMin} мин · рейтинг {film.rating}
        </p>
        <p className="max-w-prose text-base leading-relaxed text-pretty text-white/95 sm:text-lg">{film.reason}</p>
      </div>
    </article>
  )
}
