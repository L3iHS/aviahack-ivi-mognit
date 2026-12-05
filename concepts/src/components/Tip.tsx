import { useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'

const GAP = 8
const MARGIN = 8

type Side = 'bottom' | 'top' | 'left'

/**
 * Подсказка при наведении и фокусе. Доступное имя задаёт сама кнопка через aria-label.
 * Рисуется отдельным слоем поверх страницы и привязана к кнопке: её не обрезают
 * прокручиваемые контейнеры, а у края окна она сдвигается внутрь видимой области.
 */
export function Tip({ text, children, className = '', side = 'bottom' }: { text: string; children: ReactNode; className?: string; side?: Side }) {
  const anchor = useRef<HTMLSpanElement>(null)
  const bubble = useRef<HTMLSpanElement>(null)
  const [shown, setShown] = useState(false)
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null)

  useLayoutEffect(() => {
    if (!shown) {
      setPos(null)
      return
    }
    const a = anchor.current?.getBoundingClientRect()
    const b = bubble.current?.getBoundingClientRect()
    if (!a || !b) return
    const vw = document.documentElement.clientWidth
    const vh = window.innerHeight

    let left: number
    let top: number
    if (side === 'left' && a.left - GAP - b.width >= MARGIN) {
      left = a.left - GAP - b.width
      top = a.top + a.height / 2 - b.height / 2
    } else {
      const fitsAbove = a.top - GAP - b.height >= MARGIN
      const fitsBelow = a.bottom + GAP + b.height <= vh - MARGIN
      const above = side === 'top' ? fitsAbove || !fitsBelow : !fitsBelow && fitsAbove
      top = above ? a.top - GAP - b.height : a.bottom + GAP
      left = a.left + a.width / 2 - b.width / 2
    }
    left = Math.max(MARGIN, Math.min(left, vw - MARGIN - b.width))
    top = Math.max(MARGIN, Math.min(top, vh - MARGIN - b.height))
    setPos({ left, top })
  }, [shown, side, text])

  return (
    <span
      ref={anchor}
      onMouseEnter={() => setShown(true)}
      onMouseLeave={() => setShown(false)}
      onFocus={() => setShown(true)}
      onBlur={() => setShown(false)}
      className={`inline-flex ${className.includes('absolute') ? '' : 'relative'} ${className}`}
    >
      {children}
      {shown &&
        createPortal(
          <span
            ref={bubble}
            role="tooltip"
            style={{ left: pos?.left ?? 0, top: pos?.top ?? 0, opacity: pos ? 1 : 0 }}
            className="pointer-events-none fixed z-[90] w-max max-w-[calc(100vw-1rem)] rounded-lg border border-white/10 bg-surface px-2.5 py-1.5 text-sm text-fg shadow-lg transition-opacity duration-150"
          >
            {text}
          </span>,
          document.body,
        )}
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
