import { useEffect } from 'react'
import type { Film } from '../data/types'
import { Poster } from './FilmCard'

const iviUrl = (film: Film) => `https://www.ivi.ru/search/?q=${encodeURIComponent(film.title)}`

export function Evidence({ film, onAsk }: { film: Film; onAsk: () => void }) {
  return (
    <div className="flex flex-col gap-4">
      <div>
        <p className="text-sm text-muted">Почему подходит</p>
        <p className="text-xl font-semibold leading-snug text-balance">{film.reason}</p>
      </div>
      <p className="text-base leading-relaxed text-pretty">{film.evidence.fact}</p>
      <blockquote className="border-l-2 border-accent pl-4 text-lg leading-relaxed text-pretty">
        {film.evidence.quote}
      </blockquote>
      <div className="flex flex-wrap items-center gap-3">
        <a
          href={iviUrl(film)}
          target="_blank"
          rel="noreferrer"
          className="rounded-full bg-accent px-5 py-3 text-base font-semibold text-bg transition hover:brightness-110"
        >
          Смотреть на Иви
        </a>
        <a
          href={film.evidence.url}
          target="_blank"
          rel="noreferrer"
          className="rounded-full border border-line px-5 py-3 text-base font-medium hover:border-muted"
        >
          Источник: {film.evidence.source}
        </a>
        <button
          type="button"
          onClick={onAsk}
          className="px-2 py-3 text-base font-medium text-muted underline-offset-4 hover:text-fg hover:underline"
        >
          Спросить об этом фильме
        </button>
      </div>
    </div>
  )
}

export function DetailSheet({ film, onClose, onAsk }: { film: Film; onClose: () => void; onAsk: () => void }) {
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', onKey)
      document.body.style.overflow = prev
      if (opener && opener.isConnected) opener.focus({ preventScroll: true })
    }
  }, [onClose])

  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center sm:items-center" role="dialog" aria-modal="true" aria-label={film.title}>
      <button type="button" tabIndex={-1} aria-label="Закрыть" onClick={onClose} className="absolute inset-0 animate-fade bg-black/70 backdrop-blur-sm" />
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
