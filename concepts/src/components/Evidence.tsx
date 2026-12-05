import { useEffect } from 'react'
import type { Film } from '../data/types'
import { Poster } from './FilmCard'

export function Evidence({ film, onAsk }: { film: Film; onAsk: () => void }) {
  return (
    <div className="flex flex-col gap-4">
      <div>
        <p className="text-sm text-muted">Почему подходит</p>
        <p className="text-xl font-semibold leading-snug text-balance">{film.reason}</p>
      </div>
      <blockquote className="border-l-2 border-accent pl-4 text-lg leading-relaxed text-pretty">
        {film.evidence.quote}
      </blockquote>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
        <a
          href={film.evidence.url}
          target="_blank"
          rel="noreferrer"
          className="text-base font-medium text-accent underline-offset-4 hover:underline"
        >
          {film.evidence.source} — открыть на Иви
        </a>
        <button
          type="button"
          onClick={onAsk}
          className="rounded-full border border-line px-4 py-2 text-base font-medium hover:border-muted"
        >
          Спросить об этом фильме
        </button>
      </div>
    </div>
  )
}

export function DetailSheet({
  film,
  onClose,
  onAsk,
}: {
  film: Film
  onClose: () => void
  onAsk: () => void
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center sm:items-center" role="dialog" aria-modal="true" aria-label={film.title}>
      <button type="button" aria-label="Закрыть" onClick={onClose} className="absolute inset-0 animate-fade bg-black/70 backdrop-blur-sm" />
      <div className="relative flex max-h-[88vh] w-full animate-sheet flex-col gap-5 overflow-y-auto rounded-t-3xl border border-line bg-surface p-5 sm:max-w-2xl sm:flex-row sm:rounded-3xl sm:p-7">
        <Poster film={film} className="hidden w-40 shrink-0 self-start sm:block" />
        <div className="flex flex-col gap-4">
          <div className="flex items-start justify-between gap-4">
            <div>
              <h2 className="font-display text-xl font-medium leading-tight text-balance">{film.title}</h2>
              <p className="mt-1 text-sm text-muted">
                {film.year} · {film.kind} · {film.durationMin} мин
              </p>
            </div>
            <button
              type="button"
              onClick={onClose}
              autoFocus
              className="-m-2 flex size-11 shrink-0 items-center justify-center rounded-full text-2xl text-muted hover:text-fg"
              aria-label="Закрыть"
            >
              ×
            </button>
          </div>
          <Evidence film={film} onAsk={onAsk} />
        </div>
      </div>
    </div>
  )
}
