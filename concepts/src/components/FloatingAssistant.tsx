import { useEffect, useRef, useState } from 'react'
import type { Message } from '../data/types'
import { Thread } from './Thread'
import { BotIcon } from './Tip'

type Props = {
  messages: Message[]
  thinking: boolean
  onAsk: (text: string) => void | Promise<void>
}

const WIDTH = 'min(28rem, calc(100vw - 2rem))'
const EASE = 'cubic-bezier(0.2, 0.8, 0.2, 1)'

/**
 * Круг остаётся на месте. Поле раскрывается влево на одной линии с ним,
 * внутри круга аватар плавно сменяется стрелкой отправки.
 */
export function FloatingAssistant({ messages, thinking, onAsk }: Props) {
  const [open, setOpen] = useState(false)
  const [text, setText] = useState('')
  const input = useRef<HTMLInputElement>(null)
  const circle = useRef<HTMLButtonElement>(null)
  const wasOpen = useRef(false)

  useEffect(() => {
    if (open) input.current?.focus({ preventScroll: true })
    else if (wasOpen.current) circle.current?.focus({ preventScroll: true })
    wasOpen.current = open
  }, [open])

  const scope = [...messages].reverse().find((m) => m.scope?.startsWith('О фильме'))?.scope
  const hasThread = open && (messages.length > 0 || thinking)
  const canSend = !thinking && text.trim().length > 0

  const send = () => {
    if (!canSend) return
    const value = text.trim()
    setText('')
    void onAsk(value)
    input.current?.focus({ preventScroll: true })
  }

  const swap = `transform 320ms ${EASE}, opacity 220ms ease`

  return (
    <div
      className="fixed bottom-4 right-4 z-[60] size-14 sm:bottom-6 sm:right-6"
      onKeyDown={(e) => {
        if (e.key === 'Escape' && open) {
          e.stopPropagation()
          setOpen(false)
        }
      }}
    >
      {hasThread && (
        <section
          aria-label="Ответы помощника"
          className="absolute bottom-full right-0 mb-2 flex max-h-[min(26rem,calc(100dvh-10rem))] animate-pop flex-col overflow-hidden rounded-3xl border border-white/10 bg-surface/95 shadow-2xl backdrop-blur-xl"
          style={{ width: WIDTH }}
        >
          {scope && <p className="border-b border-white/10 px-4 py-2.5 text-sm text-muted">{scope}</p>}
          <div className="overflow-y-auto p-4">
            <Thread messages={messages} thinking={thinking} showScope={false} />
          </div>
        </section>
      )}

      <div
        className={`absolute bottom-0 right-0 h-14 overflow-hidden rounded-full border transition-[width,background-color,border-color,box-shadow] duration-300 focus-within:border-white/30 focus-within:shadow-[0_0_0_4px_rgb(255_255_255/0.05)] ${
          open ? 'border-white/15 bg-surface/95 shadow-2xl backdrop-blur-xl' : 'border-transparent bg-transparent'
        }`}
        style={{ width: open ? WIDTH : '3.5rem', transitionTimingFunction: EASE }}
      >
        <div
          inert={!open}
          className="absolute right-0 top-0 flex h-full items-center gap-1 pl-2 pr-14"
          style={{
            width: WIDTH,
            opacity: open ? 1 : 0,
            transition: `opacity ${open ? '220ms ease 120ms' : '120ms ease'}`,
          }}
        >
          <button
            type="button"
            aria-label="Свернуть помощника"
            onClick={() => setOpen(false)}
            className="flex size-8 shrink-0 items-center justify-center rounded-full text-muted outline-none transition hover:bg-white/10 hover:text-fg focus-visible:ring-1 focus-visible:ring-white/50"
          >
            <svg viewBox="0 0 24 24" className="size-4" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
              <path d="m6 6 12 12M18 6 6 18" />
            </svg>
          </button>
          <input
            ref={input}
            value={text}
            aria-label="Спросите о подборке"
            placeholder="Спросите о подборке"
            autoComplete="off"
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key !== 'Enter') return
              if (e.nativeEvent.isComposing || e.keyCode === 229) return
              e.preventDefault()
              send()
            }}
            className="h-full min-w-0 flex-1 bg-transparent px-2 text-base text-fg outline-none placeholder:text-muted"
          />
        </div>
      </div>

      <button
        ref={circle}
        type="button"
        aria-label={open ? 'Отправить' : 'Открыть помощника'}
        aria-expanded={open}
        aria-disabled={open && !canSend}
        onClick={() => (open ? send() : setOpen(true))}
        className="absolute bottom-0 right-0 flex size-14 items-center justify-center rounded-full bg-accent text-bg shadow-xl outline-none focus-visible:ring-2 focus-visible:ring-fg focus-visible:ring-offset-2 focus-visible:ring-offset-bg"
      >
        <span
          className="absolute flex size-8 items-center justify-center"
          style={{ opacity: open ? 0 : 1, transform: open ? 'scale(0.6) rotate(-30deg)' : 'none', transition: swap }}
        >
          <BotIcon className="size-8" />
        </span>
        <span
          className="absolute flex size-6 items-center justify-center"
          style={{ opacity: open ? (canSend ? 1 : 0.55) : 0, transform: open ? 'none' : 'scale(0.6) rotate(30deg)', transition: swap }}
        >
          <svg viewBox="0 0 24 24" className="size-6" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M5 12h14M13 6l6 6-6 6" />
          </svg>
        </span>
      </button>
    </div>
  )
}
