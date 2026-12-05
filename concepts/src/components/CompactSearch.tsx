import { useRef, useState } from 'react'
import type { Session } from '../hooks/useSession'
import { Composer } from './Composer'

/** Новый поиск из шапки: кнопка раскрывается в поле с фокусом. */
export function CompactSearch({ session }: { session: Session }) {
  const [open, setOpen] = useState(false)
  const button = useRef<HTMLButtonElement>(null)

  const close = () => {
    setOpen(false)
    requestAnimationFrame(() => button.current?.focus())
  }

  if (!open) {
    return (
      <button
        ref={button}
        type="button"
        onClick={() => setOpen(true)}
        className="flex h-11 shrink-0 items-center gap-2 rounded-full border border-line px-4 text-base font-medium transition hover:border-muted"
      >
        <svg viewBox="0 0 24 24" className="size-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
          <circle cx="11" cy="11" r="6.5" />
          <path d="m16 16 4 4" />
        </svg>
        Новый поиск
      </button>
    )
  }

  return (
    <div className="w-full animate-fade sm:w-[30rem]">
      <Composer
        autoFocus
        placeholder="Новый поиск: что ещё посмотреть?"
        button="Искать"
        hint="Текущая подборка закроется. Esc — отменить."
        onEscape={close}
        onSubmit={session.search}
      />
    </div>
  )
}
