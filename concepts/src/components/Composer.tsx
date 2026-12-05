import { useState } from 'react'
import type { Session } from '../hooks/useSession'
import type { Mode } from '../data/types'

const modes: { id: Mode; label: string }[] = [
  { id: 'search', label: 'Новый поиск' },
  { id: 'ask', label: 'Вопрос' },
  { id: 'refine', label: 'Уточнить' },
]

export function Composer({ session, className = '' }: { session: Session; className?: string }) {
  const [text, setText] = useState('')
  const { mode, status, targetFilm, thinking } = session
  const ready = status === 'ready'
  const busy = status === 'loading' || thinking

  const copy = {
    search: {
      hint: 'Начнёт новый поиск. Текущая подборка закроется.',
      placeholder: 'Что хотите посмотреть?',
      button: 'Искать',
    },
    ask: {
      hint: targetFilm
        ? `Вопрос о «${targetFilm.title}». Подборка и позиция в ней останутся.`
        : 'Вопрос о подборке. Она останется на месте.',
      placeholder: targetFilm ? `Спросите про «${targetFilm.title}»` : 'Спросите про эту подборку',
      button: 'Спросить',
    },
    refine: {
      hint: 'Изменит условия, подборка обновится.',
      placeholder: 'Например: только короче 100 минут',
      button: 'Обновить',
    },
  }[ready ? mode : 'search']

  const send = () => {
    if (!text.trim() || busy) return
    session.submit(text)
    setText('')
  }

  return (
    <form
      className={`flex flex-col gap-2 ${className}`}
      onSubmit={(e) => {
        e.preventDefault()
        send()
      }}
    >
      {ready && (
        <div role="radiogroup" aria-label="Что сделает отправка" className="flex gap-1 rounded-full bg-raised p-1">
          {modes.map((m) => (
            <button
              key={m.id}
              type="button"
              role="radio"
              aria-checked={mode === m.id}
              onClick={() => session.setMode(m.id)}
              className={`flex-1 rounded-full px-3 py-1.5 text-sm font-medium transition ${mode === m.id ? 'bg-fg text-bg' : 'text-muted hover:text-fg'}`}
            >
              {m.label}
            </button>
          ))}
        </div>
      )}
      {ready && mode === 'ask' && targetFilm && (
        <button
          type="button"
          onClick={() => session.askAbout(null)}
          className="flex w-fit items-center gap-2 rounded-full border border-line px-3 py-1 text-sm text-fg hover:border-muted"
        >
          «{targetFilm.title}»
          <span aria-hidden="true">×</span>
          <span className="sr-only">Спрашивать о всей подборке</span>
        </button>
      )}
      <div className="flex items-end gap-2 rounded-2xl border border-line bg-surface p-2 focus-within:border-muted">
        <label className="sr-only" htmlFor="composer-input">
          {copy.placeholder}
        </label>
        <textarea
          id="composer-input"
          rows={1}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
              e.preventDefault()
              send()
            }
          }}
          placeholder={copy.placeholder}
          className="max-h-32 min-h-11 flex-1 resize-none bg-transparent px-3 py-2 text-base text-fg placeholder:text-muted focus:outline-none"
        />
        <button
          type="submit"
          disabled={busy || !text.trim()}
          className="h-11 shrink-0 rounded-xl bg-accent px-5 text-base font-semibold text-bg transition hover:brightness-110 disabled:opacity-40"
        >
          {busy ? '…' : copy.button}
        </button>
      </div>
      <p className="px-1 text-sm text-muted" aria-live="polite">
        {ready ? copy.hint : 'Опишите настроение, сюжет или сцену, которую помните.'}
      </p>
    </form>
  )
}
