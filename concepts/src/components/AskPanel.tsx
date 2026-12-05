import { useEffect } from 'react'
import type { Film } from '../data/types'
import type { Session } from '../hooks/useSession'
import { Composer } from './Composer'
import { Thread } from './Thread'

/** Небольшое поле вопроса с явным контекстом. Подборка за ним остаётся на месте. */
export function AskPanel({ session, film, onClose }: { session: Session; film: Film | null; onClose: () => void }) {
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null
    return () => {
      if (opener && opener.isConnected) opener.focus({ preventScroll: true })
    }
  }, [])

  return (
    <section
      role="dialog"
      aria-label={film ? `Вопрос о фильме «${film.title}»` : 'Вопрос о подборке'}
      onKeyDown={(e) => e.key === 'Escape' && onClose()}
      className="fixed inset-x-3 bottom-3 z-40 flex max-h-[70dvh] animate-sheet flex-col gap-3 rounded-3xl border border-line bg-surface p-4 shadow-2xl sm:left-auto sm:right-6 sm:bottom-6 sm:w-[26rem]"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="font-display text-base font-medium leading-snug text-balance">
            {film ? `Вопрос о «${film.title}»` : 'Вопрос о подборке'}
          </h2>
          <p className="text-sm text-muted">Подборка и место в ней останутся на месте.</p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Закрыть"
          className="-m-2 flex size-11 shrink-0 items-center justify-center rounded-full text-2xl text-muted hover:text-fg"
        >
          ×
        </button>
      </div>
      {(session.messages.length > 0 || session.thinking) && (
        <Thread messages={session.messages.slice(-4)} thinking={session.thinking} className="min-h-0 overflow-y-auto" />
      )}
      <Composer
        autoFocus
        busy={session.thinking}
        placeholder={film ? `Спросите про «${film.title}»` : 'Например: только короче 100 минут'}
        button="Спросить"
        hint={film ? undefined : 'Спросите или попросите изменить условия.'}
        onEscape={onClose}
        onSubmit={(t) => session.ask(t, film?.id ?? null)}
      />
    </section>
  )
}
