import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'

type Props = {
  open: boolean
  onOpenChange: (open: boolean) => void
  label: string
  icon: ReactNode
  collapsedRem: number
  expandedRem?: number
  placeholder: string
  submitLabel: string
  onSubmit: (text: string) => void | Promise<void>
  busy?: boolean
  panel?: ReactNode
  /** Иконка прижата к левому краю и заполняет кнопку по высоте. */
  edgeIcon?: boolean
}

/**
 * Одно поле в двух состояниях: кнопка и поле ввода. Закрытое состояние занимает
 * место в шапке, раскрытое растёт влево от правого края и не двигает соседей.
 */
export function SmartField({ open, onOpenChange, label, icon, collapsedRem, expandedRem = 28, placeholder, submitLabel, onSubmit, busy = false, panel, edgeIcon = false }: Props) {
  const [text, setText] = useState('')
  const input = useRef<HTMLInputElement>(null)
  const opener = useRef<HTMLButtonElement>(null)
  const wasOpen = useRef(false)

  useEffect(() => {
    if (open) input.current?.focus({ preventScroll: true })
    else if (wasOpen.current) opener.current?.focus({ preventScroll: true })
    wasOpen.current = open
  }, [open])

  const send = () => {
    const value = text.trim()
    if (!value || busy) return
    setText('')
    void onSubmit(value)
  }

  return (
    <div
      className={`relative h-11 shrink-0 ${open ? 'max-sm:order-last max-sm:w-full max-sm:basis-full sm:w-(--cw)' : 'w-11 sm:w-(--cw)'}`}
      style={{ '--cw': `${collapsedRem}rem`, '--ew': `min(${expandedRem}rem, calc(100vw - 2rem))` } as CSSProperties}
    >
      <div
        className={`absolute right-0 top-0 flex flex-col items-end transition-[width] duration-300 ease-[cubic-bezier(0.2,0.8,0.2,1)] ${open ? 'z-40 w-full sm:w-(--ew)' : 'z-10 w-full'}`}
      >
        <form
          onSubmit={(e) => {
            e.preventDefault()
            send()
          }}
          className="relative flex h-11 w-full items-center rounded-full border border-white/10 bg-white/[0.07] backdrop-blur-xl transition-colors hover:border-white/20 has-[input:focus-visible]:border-white/30 has-[input:focus-visible]:bg-white/[0.1]"
        >
          <button
            ref={opener}
            type="button"
            tabIndex={open ? -1 : 0}
            aria-expanded={open}
            aria-label={label}
            onClick={() => onOpenChange(true)}
            className={`absolute inset-0 flex items-center rounded-full text-sm font-medium outline-none transition-opacity duration-200 focus-visible:ring-1 focus-visible:ring-white/40 ${edgeIcon ? 'justify-start gap-2.5 pr-4' : 'justify-center gap-2'} ${open ? 'pointer-events-none opacity-0' : 'opacity-100 delay-100'}`}
          >
            {icon}
            <span className="hidden sm:inline">{label}</span>
          </button>
          <div className={`flex w-full min-w-0 items-center gap-1 pl-4 pr-1 transition-opacity duration-200 ${open ? 'opacity-100 delay-150' : 'pointer-events-none opacity-0'}`}>
            <input
              ref={input}
              value={text}
              tabIndex={open ? 0 : -1}
              aria-label={placeholder}
              placeholder={placeholder}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Escape') {
                  e.stopPropagation()
                  onOpenChange(false)
                } else if (e.key === 'Enter' && (e.nativeEvent.isComposing || e.keyCode === 229)) {
                  e.preventDefault()
                }
              }}
              className="min-w-0 flex-1 bg-transparent text-base text-fg outline-none placeholder:text-muted"
            />
            <button
              type="button"
              tabIndex={open ? 0 : -1}
              aria-label="Закрыть"
              onClick={() => onOpenChange(false)}
              className="flex size-9 shrink-0 items-center justify-center rounded-full text-lg text-muted outline-none transition hover:text-fg focus-visible:ring-2 focus-visible:ring-accent/60"
            >
              ×
            </button>
            <button
              type="submit"
              tabIndex={open ? 0 : -1}
              disabled={busy || !text.trim()}
              aria-label={submitLabel}
              className="flex size-9 shrink-0 items-center justify-center rounded-full bg-accent text-bg outline-none transition hover:brightness-110 focus-visible:ring-2 focus-visible:ring-fg disabled:opacity-40"
            >
              <svg viewBox="0 0 24 24" className="size-4" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M5 12h14M13 6l6 6-6 6" />
              </svg>
            </button>
          </div>
        </form>
        {open && panel}
      </div>
    </div>
  )
}
