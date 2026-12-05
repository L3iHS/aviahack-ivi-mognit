import type { ReactNode } from 'react'

/** Подсказка при наведении и фокусе. Доступное имя задаёт сама кнопка через aria-label. */
export function Tip({ text, children, className = '', side = 'bottom' }: { text: string; children: ReactNode; className?: string; side?: 'bottom' | 'top' | 'left' }) {
  const pos =
    side === 'top' ? 'bottom-full mb-2 right-0' : side === 'left' ? 'right-full mr-2 top-1/2 -translate-y-1/2' : 'top-full mt-2 right-0'
  return (
    <span className={`group/tip inline-flex ${className.includes('absolute') ? '' : 'relative'} ${className}`}>
      {children}
      <span
        role="tooltip"
        className={`pointer-events-none absolute z-10 whitespace-nowrap rounded-lg border border-white/10 bg-surface px-2.5 py-1.5 text-sm text-fg opacity-0 shadow-lg transition-opacity duration-150 group-hover/tip:opacity-100 group-focus-within/tip:opacity-100 ${pos}`}
      >
        {text}
      </span>
    </span>
  )
}

export function BotIcon({ className = 'size-[60%]' }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
      <rect x="4.5" y="8" width="15" height="11" rx="4" />
      <path d="M12 8V5" />
      <circle cx="12" cy="4" r="0.8" fill="currentColor" />
      <circle cx="9" cy="13.5" r="0.9" fill="currentColor" stroke="none" />
      <circle cx="15" cy="13.5" r="0.9" fill="currentColor" stroke="none" />
    </svg>
  )
}

export function BotAvatar({ className = 'size-9' }: { className?: string }) {
  return (
    <span className={`inline-flex shrink-0 items-center justify-center rounded-full bg-accent text-bg ${className}`}>
      <BotIcon />
    </span>
  )
}
