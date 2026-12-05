import { useEffect, useRef, useState } from 'react'
import type { Message } from '../data/types'
import { Thread } from './Thread'
import { BotAvatar } from './Tip'

type Props = {
  messages: Message[]
  thinking: boolean
  onAsk: (text: string) => void | Promise<void>
}

export function FloatingAssistant({ messages, thinking, onAsk }: Props) {
  const [open, setOpen] = useState(false)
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
    if (!value || thinking) return
    setText('')
    void onAsk(value)
  }

  return (
    <div className="fixed bottom-4 right-4 z-[60] flex flex-col items-end gap-3 sm:bottom-6 sm:right-6">
      {open && (
        <section
          aria-label="Помощник"
          className="flex max-h-[min(34rem,calc(100dvh-8rem))] w-[min(24rem,calc(100vw-2rem))] animate-pop flex-col overflow-hidden rounded-3xl border border-white/10 bg-surface/95 shadow-2xl backdrop-blur-xl"
          onKeyDown={(e) => {
            if (e.key === 'Escape') setOpen(false)
          }}
        >
          <div className="flex items-center gap-3 border-b border-white/10 px-4 py-3">
            <BotAvatar className="size-8" />
            <p className="flex-1 text-base font-medium">Помощник</p>
            <button
              type="button"
              aria-label="Свернуть помощника"
              onClick={() => setOpen(false)}
              className="flex size-9 items-center justify-center rounded-full text-lg text-muted outline-none transition hover:text-fg focus-visible:ring-2 focus-visible:ring-accent/60"
            >
              ×
            </button>
          </div>
          <div className="min-h-24 flex-1 overflow-y-auto p-4">
            <Thread messages={messages} thinking={thinking} empty="Спросите о подборке: чем фильмы отличаются, что выбрать на вечер." />
          </div>
          <form
            onSubmit={(e) => {
              e.preventDefault()
              send()
            }}
            className="flex items-center gap-1 border-t border-white/10 py-2 pl-4 pr-2"
          >
            <input
              ref={input}
              value={text}
              aria-label="Спросите о подборке"
              placeholder="Спросите о подборке"
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && (e.nativeEvent.isComposing || e.keyCode === 229)) e.preventDefault()
              }}
              className="min-w-0 flex-1 bg-transparent text-base text-fg outline-none placeholder:text-muted"
            />
            <button
              type="submit"
              disabled={thinking || !text.trim()}
              aria-label="Спросить"
              className="flex size-9 shrink-0 items-center justify-center rounded-full bg-accent text-bg outline-none transition hover:brightness-110 focus-visible:ring-2 focus-visible:ring-fg disabled:opacity-40"
            >
              <svg viewBox="0 0 24 24" className="size-4" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M5 12h14M13 6l6 6-6 6" />
              </svg>
            </button>
          </form>
        </section>
      )}
      <button
        ref={opener}
        type="button"
        aria-label={open ? 'Свернуть помощника' : 'Открыть помощника'}
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        className="rounded-full shadow-xl outline-none transition hover:scale-105 focus-visible:ring-2 focus-visible:ring-fg"
      >
        <BotAvatar className="size-14" />
      </button>
    </div>
  )
}
