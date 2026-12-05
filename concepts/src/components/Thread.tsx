import { useEffect, useRef } from 'react'
import type { Message } from '../data/types'

export function MessageBubble({ m, showScope = true }: { m: Message; showScope?: boolean }) {
  const user = m.role === 'user'
  return (
    <div className={`flex animate-rise flex-col gap-1 ${user ? 'items-end' : 'items-start'}`}>
      {showScope && m.scope && <span className="text-sm text-muted">{m.scope}</span>}
      <div
        className={`max-w-[92%] rounded-2xl px-4 py-3 text-base leading-relaxed text-pretty ${user ? 'bg-raised' : 'border border-line bg-surface'}`}
      >
        {m.text}
        {m.source && (
          <a
            href={m.source.url}
            target="_blank"
            rel="noreferrer"
            className="mt-2 block text-sm font-medium text-accent underline-offset-4 hover:underline"
          >
            Источник: {m.source.label}
          </a>
        )}
      </div>
    </div>
  )
}

export function Thinking() {
  return (
    <p className="animate-shimmer text-sm text-muted" role="status">
      Смотрю подборку…
    </p>
  )
}

export function Thread({
  messages,
  thinking,
  empty,
  className = '',
  showScope = true,
}: {
  messages: Message[]
  thinking: boolean
  empty?: string
  className?: string
  showScope?: boolean
}) {
  const end = useRef<HTMLDivElement>(null)
  useEffect(() => {
    end.current?.scrollIntoView({ block: 'nearest' })
  }, [messages.length, thinking])
  return (
    <div className={`flex flex-col gap-3 ${className}`} aria-live="polite">
      {messages.length === 0 && empty && <p className="text-base text-muted">{empty}</p>}
      {messages.map((m) => (
        <MessageBubble key={m.id} m={m} showScope={showScope} />
      ))}
      {thinking && <Thinking />}
      <div ref={end} />
    </div>
  )
}
