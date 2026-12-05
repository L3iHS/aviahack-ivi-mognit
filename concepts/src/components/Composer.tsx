import { useEffect, useId, useRef, useState } from 'react'

type Props = {
  onSubmit: (text: string) => void | Promise<void>
  placeholder: string
  button: string
  hint?: string
  busy?: boolean
  autoFocus?: boolean
  onEscape?: () => void
  id?: string
  className?: string
}

/** Поле ввода без режимов: смысл задаёт место, где оно открыто. */
export function Composer({ onSubmit, placeholder, button, hint, busy = false, autoFocus = false, onEscape, id, className = '' }: Props) {
  const [text, setText] = useState('')
  const auto = useId()
  const inputId = id ?? auto
  const ref = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    if (autoFocus) ref.current?.focus()
  }, [autoFocus])

  const send = () => {
    if (!text.trim() || busy) return
    const value = text
    setText('')
    void onSubmit(value)
  }

  return (
    <form
      className={`flex flex-col gap-2 ${className}`}
      onSubmit={(e) => {
        e.preventDefault()
        send()
      }}
    >
      <div className="flex items-end gap-2 rounded-[1.75rem] border border-white/10 bg-white/[0.07] p-1.5 backdrop-blur-xl transition hover:border-white/20 has-[textarea:focus-visible]:border-white/30 has-[textarea:focus-visible]:bg-white/[0.1]">
        <label className="sr-only" htmlFor={inputId}>
          {placeholder}
        </label>
        <textarea
          ref={ref}
          id={inputId}
          rows={1}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Escape' && onEscape) {
              e.stopPropagation()
              onEscape()
              return
            }
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
              e.preventDefault()
              send()
            }
          }}
          placeholder={placeholder}
          className="max-h-32 min-h-11 flex-1 resize-none bg-transparent px-3 py-2 text-base text-fg outline-none placeholder:text-muted"
        />
        <button
          type="submit"
          disabled={busy || !text.trim()}
          className="h-11 shrink-0 rounded-full bg-accent px-5 text-base font-semibold text-bg transition hover:brightness-110 disabled:opacity-40"
        >
          {busy ? '…' : button}
        </button>
      </div>
      {hint && (
        <p className="px-1 text-sm text-muted" aria-live="polite">
          {hint}
        </p>
      )}
    </form>
  )
}
