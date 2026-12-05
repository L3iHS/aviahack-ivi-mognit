import { useEffect, useRef, useState } from 'react'
import type { Film } from '../data/types'
import type { Session } from '../hooks/useSession'
import { Composer } from './Composer'
import { Poster } from './FilmCard'
import { Thread } from './Thread'
import { BotAvatar, Tip } from './Tip'

export function DetailSheet({ film, session, onClose }: { film: Film; session: Session; onClose: () => void }) {
  const [assist, setAssist] = useState(false)
  const avatar = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', onKey)
      document.body.style.overflow = prev
      opener?.focus({ preventScroll: true })
    }
  }, [onClose])

  const closeAssist = () => {
    setAssist(false)
    requestAnimationFrame(() => avatar.current?.focus({ preventScroll: true }))
  }

  return (
    <div className="fixed inset-0 z-[60] flex items-end justify-center sm:items-center sm:p-6">
      <button type="button" tabIndex={-1} aria-label="Закрыть" onClick={onClose} className="absolute inset-0 animate-fade bg-black/70 backdrop-blur-sm" />
      <div
        role="dialog"
        aria-modal="true"
        aria-label={film.title}
        className="relative flex max-h-[92dvh] w-full animate-rise flex-col rounded-t-3xl border border-white/10 bg-surface/95 shadow-2xl backdrop-blur-xl sm:max-w-3xl sm:rounded-3xl"
      >
        <div className="absolute right-3 top-3 z-10 flex items-center gap-2">
          <button
            type="button"
            autoFocus
            onClick={onClose}
            aria-label="Закрыть"
            className="flex size-10 items-center justify-center rounded-full border border-white/10 text-lg text-muted transition hover:border-white/30 hover:text-fg"
          >
            ×
          </button>
        </div>

        <div className="overflow-y-auto p-5 sm:p-8">
          <header className="flex items-start gap-5 pt-12 sm:gap-7 sm:pr-12 sm:pt-0">
            <div className="flex w-36 shrink-0 flex-col gap-3 sm:w-44">
              <Poster film={film} />
              <div className="flex items-center justify-between">
                <Tip text="Смотреть на Иви" side="top" className="relative">
                  <a
                    href={film.evidence.url}
                    target="_blank"
                    rel="noreferrer"
                    aria-label={`Смотреть «${film.title}» на Иви`}
                    className="flex size-10 items-center justify-center gap-1.5 rounded-full bg-accent text-sm font-semibold text-bg transition hover:brightness-110 sm:w-auto sm:px-3.5"
                  >
                    <svg viewBox="0 0 24 24" className="size-4" fill="currentColor" aria-hidden="true">
                      <path d="M8 5v14l11-7z" />
                    </svg>
                    <span className="hidden sm:inline">Иви</span>
                  </a>
                </Tip>
                <Tip text={`Источник: ${film.evidence.source}`} side="top" className="relative">
                  <a
                    href={film.evidence.url}
                    target="_blank"
                    rel="noreferrer"
                    aria-label={`Источник: ${film.evidence.source}`}
                    className="flex size-10 items-center justify-center rounded-full border border-white/10 text-muted transition hover:border-white/30 hover:text-fg"
                  >
                    <svg viewBox="0 0 24 24" className="size-4" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5" />
                    </svg>
                  </a>
                </Tip>
                <Tip text="Помощник" side="top" className="relative">
                  <button
                    ref={avatar}
                    type="button"
                    aria-expanded={assist}
                    aria-label={`Помощник: спросить о фильме «${film.title}»`}
                    onClick={() => (assist ? closeAssist() : setAssist(true))}
                    className="block size-10 rounded-full transition hover:scale-105"
                  >
                    <BotAvatar className="size-full" />
                  </button>
                </Tip>
              </div>
            </div>
            <div className="flex min-w-0 flex-col justify-center gap-2">
              <h2 className="font-display text-2xl font-semibold leading-tight text-balance sm:text-3xl">{film.title}</h2>
              <p className="text-sm text-muted">
                {film.year} · {film.kind} · {film.durationMin} мин
              </p>
              <p className="text-base leading-relaxed text-pretty">{film.reason}</p>
            </div>
          </header>

          <div className="mt-7 flex flex-col gap-4 text-base leading-relaxed text-pretty">
            <p>{film.evidence.fact}</p>
            <blockquote className="border-l-2 border-accent pl-4 text-muted">{film.evidence.quote}</blockquote>
          </div>
        </div>

        {assist && (
          <section
            aria-label="Помощник"
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                e.stopPropagation()
                closeAssist()
              }
            }}
            className="absolute bottom-4 right-4 z-20 flex max-h-[65%] w-[min(25rem,calc(100%-2rem))] origin-bottom-right animate-pop flex-col gap-3 rounded-3xl border border-white/10 bg-surface p-4 shadow-2xl"
          >
            <div className="flex items-center gap-2">
              <BotAvatar className="size-9" />
              <p className="min-w-0 flex-1 truncate text-sm text-muted">Помощник · «{film.title}»</p>
              <button type="button" onClick={closeAssist} aria-label="Закрыть помощника" className="flex size-8 items-center justify-center rounded-full text-lg text-muted hover:text-fg">
                ×
              </button>
            </div>
            {(session.messages.length > 0 || session.thinking) && <Thread messages={session.messages.slice(-4)} thinking={session.thinking} className="min-h-0 overflow-y-auto" />}
            <Composer autoFocus busy={session.thinking} placeholder={`Спросите про «${film.title}»`} button="Спросить" onSubmit={(t) => session.ask(t, film.id)} onEscape={closeAssist} />
          </section>
        )}

      </div>
    </div>
  )
}
