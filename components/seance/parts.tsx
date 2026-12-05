'use client'

import {
  createContext,
  useContext,
  useEffect,
  useId,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactNode,
  type Ref,
} from 'react'
import { ArrowUpRight, ChevronDown, CornerUpLeft, Loader2, Search, SendHorizontal, Sparkles } from 'lucide-react'
import { EXAMPLES, type Collection, type Film } from '@/lib/data'
import { visibleFilms, type Message, type Seance } from '@/lib/engine'
import { cn } from '@/lib/utils'

export const LayoutContext = createContext({ phone: false })
export const usePhone = () => useContext(LayoutContext).phone

export function Brand({ className }: { className?: string }) {
  return (
    <div className={cn('flex items-center gap-2', className)}>
      <span className="flex size-7 items-center justify-center rounded-lg bg-primary" aria-hidden="true">
        <svg viewBox="0 0 24 24" className="size-4 fill-primary-foreground">
          <path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.4-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5Z" />
        </svg>
      </span>
      <span className="text-lg font-extrabold tracking-tight">Сеанс</span>
    </div>
  )
}

export function AgentMark({ className }: { className?: string }) {
  return (
    <span
      className={cn('flex size-6 shrink-0 items-center justify-center rounded-full bg-primary/15 text-accent-text', className)}
      aria-hidden="true"
    >
      <Sparkles className="size-3.5" />
    </span>
  )
}

export function isSendKey(e: KeyboardEvent) {
  return e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229
}

interface ComposerProps {
  value: string
  onChange: (v: string) => void
  onSend: () => void
  placeholder: string
  label: string
  sendLabel: string
  tone: 'new' | 'agent'
  inputRef?: Ref<HTMLInputElement>
  disabled?: boolean
  describedBy?: string
  size?: 'md' | 'sm'
}

export function Composer({
  value,
  onChange,
  onSend,
  placeholder,
  label,
  sendLabel,
  tone,
  inputRef,
  disabled,
  describedBy,
  size = 'md',
}: ComposerProps) {
  const id = useId()
  const local = useRef<HTMLInputElement | null>(null)
  const setRefs = (el: HTMLInputElement | null) => {
    local.current = el
    if (typeof inputRef === 'function') inputRef(el)
    else if (inputRef) (inputRef as { current: HTMLInputElement | null }).current = el
  }
  const send = () => {
    if (!value.trim() || disabled) return
    onSend()
    local.current?.focus({ preventScroll: true })
  }
  return (
    <div
      className={cn(
        'flex items-center gap-2 rounded-xl border bg-card pl-3 pr-1.5 transition-colors',
        size === 'md' ? 'h-12' : 'h-11',
        tone === 'agent'
          ? 'border-primary/60 focus-within:border-primary focus-within:ring-2 focus-within:ring-primary/30'
          : 'border-border focus-within:border-foreground/70 focus-within:ring-2 focus-within:ring-foreground/20',
        disabled && 'opacity-60',
      )}
    >
      {tone === 'agent' ? (
        <Sparkles className="size-4 shrink-0 text-accent-text" aria-hidden="true" />
      ) : (
        <Search className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
      )}
      <label htmlFor={id} className="sr-only">
        {label}
      </label>
      <input
        id={id}
        ref={setRefs}
        value={value}
        disabled={disabled}
        aria-describedby={describedBy}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (isSendKey(e)) {
            e.preventDefault()
            send()
          }
        }}
        enterKeyHint="send"
        autoComplete="off"
        placeholder={placeholder}
        className="min-w-0 flex-1 bg-transparent text-[15px] text-foreground outline-none placeholder:text-muted-foreground"
      />
      <button
        type="button"
        onClick={send}
        disabled={disabled || !value.trim()}
        className={cn(
          'flex h-9 shrink-0 items-center gap-1.5 rounded-lg px-3 text-sm font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-40',
          tone === 'agent'
            ? 'bg-primary text-primary-foreground hover:bg-primary/90'
            : 'bg-foreground text-background hover:bg-foreground/90',
        )}
      >
        <span>{sendLabel}</span>
        <SendHorizontal className="size-4" aria-hidden="true" />
      </button>
    </div>
  )
}

export function Poster({ film, className }: { film: Film; className?: string }) {
  const h = film.hue
  return (
    <div
      className={cn('relative flex shrink-0 flex-col justify-between overflow-hidden rounded-lg p-2', className)}
      style={{
        background: `linear-gradient(165deg, hsl(${h} 70% 42%) 0%, hsl(${(h + 28) % 360} 60% 16%) 62%, hsl(${h} 30% 7%) 100%)`,
      }}
      aria-hidden="true"
    >
      <svg viewBox="0 0 24 24" className="size-4 fill-white/90">
        <path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.4-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5Z" />
      </svg>
      <div>
        <p className="line-clamp-3 text-[11px] font-extrabold uppercase leading-tight tracking-wide text-white/95 break-words">
          {film.title}
        </p>
        <p className="mt-0.5 text-[10px] font-medium text-white/70 tabular-nums">{film.year}</p>
      </div>
    </div>
  )
}

export function MovieCard({ film, index }: { film: Film; index: number }) {
  const [open, setOpen] = useState(false)
  const panelId = useId()
  const phone = usePhone()
  return (
    <article
      className="flex gap-3 rounded-2xl border border-border bg-card p-3 sm:gap-4"
      aria-label={`${film.title}, ${film.year}`}
      data-card-index={index}
    >
      <Poster film={film} className={phone ? 'h-32 w-[84px]' : 'h-40 w-[108px]'} />
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          {film.badge && (
            <span className="rounded-full bg-primary/15 px-2 py-0.5 text-xs font-semibold text-accent-text">
              {film.badge}
            </span>
          )}
        </div>
        <h3
          title={film.title}
          className="mt-1 line-clamp-3 text-pretty break-words text-base font-bold leading-snug text-foreground"
        >
          {film.title}
        </h3>
        <p className="mt-0.5 text-sm text-muted-foreground">
          <span className="tabular-nums">{film.year}</span> · {film.genre}
        </p>
        <p className="mt-2 text-xs font-semibold text-accent-text">Почему подходит</p>
        <p className="text-sm leading-relaxed text-foreground/90">{film.reason}</p>
        {film.evidence && (
          <div className="mt-2">
            <button
              type="button"
              aria-expanded={open}
              aria-controls={panelId}
              onClick={() => setOpen((v) => !v)}
              className="inline-flex min-h-9 items-center gap-1.5 rounded-lg border border-border px-2.5 text-sm font-medium text-foreground transition-colors hover:border-foreground/40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
            >
              Подтверждение из субтитров
              <span className="tabular-nums text-accent-text">{film.evidence.timecode}</span>
              <ChevronDown className={cn('size-4 transition-transform', open && 'rotate-180')} aria-hidden="true" />
            </button>
            {open && (
              <div id={panelId} className="mt-2 rounded-xl border border-border bg-background p-3 text-sm">
                <p className="text-xs font-semibold tabular-nums text-muted-foreground">
                  Реплика начинается на {film.evidence.timecode}
                </p>
                {film.evidence.before && <p className="mt-2 text-muted-foreground">{film.evidence.before}</p>}
                <p className="mt-1 border-l-2 border-primary pl-3 font-medium text-foreground">
                  {film.evidence.quote}
                </p>
                {film.evidence.after && <p className="mt-1 text-muted-foreground">{film.evidence.after}</p>}
              </div>
            )}
          </div>
        )}
      </div>
    </article>
  )
}

export function EmptyState({
  query,
  onPick,
  onBack,
  backLabel,
}: {
  query: string
  onPick: (q: string) => void
  onBack?: () => void
  backLabel?: string
}) {
  return (
    <div className="rounded-2xl border border-dashed border-border bg-card/50 p-5 text-center">
      <p className="text-base font-bold text-foreground text-pretty">Ничего не нашлось по «{query}»</p>
      <p className="mx-auto mt-1 max-w-sm text-sm leading-relaxed text-muted-foreground text-pretty">
        В демо-каталоге нет фильма, который подходил бы под этот запрос, и мы не станем придумывать совпадение.
        Попробуйте название или фразу из фильма.
      </p>
      <div className="mt-4 flex flex-wrap justify-center gap-2">
        {EXAMPLES.map((e) => (
          <button
            key={e}
            type="button"
            onClick={() => onPick(e)}
            className="min-h-9 rounded-full border border-border px-3 text-sm text-foreground transition-colors hover:border-foreground/50"
          >
            {e.length > 28 ? `${e.slice(0, 26)}…` : e}
          </button>
        ))}
      </div>
      {onBack && (
        <button
          type="button"
          onClick={onBack}
          className="mt-4 inline-flex min-h-9 items-center gap-1.5 text-sm font-semibold text-accent-text hover:underline"
        >
          <CornerUpLeft className="size-4" aria-hidden="true" />
          {backLabel}
        </button>
      )}
    </div>
  )
}

export function BackLink({ seance }: { seance: Seance }) {
  const { parent, dispatch, active } = seance
  if (!parent || !active) return null
  return (
    <button
      type="button"
      onClick={() => dispatch({ type: 'back' })}
      className="inline-flex min-h-9 max-w-full items-center gap-1.5 rounded-lg border border-border bg-card px-3 text-sm font-medium text-foreground transition-colors hover:border-foreground/40"
    >
      <CornerUpLeft className="size-4 shrink-0 text-accent-text" aria-hidden="true" />
      <span className="truncate">К подборке «{parent.query}»</span>
    </button>
  )
}

export function CollectionHead({ c, children }: { c: Collection; children?: ReactNode }) {
  return (
    <div>
      <p className="text-xs font-semibold text-accent-text">
        {c.kind === 'check' ? 'Ответ агента' : c.kind === 'empty' ? 'Пустая выдача' : 'Подборка'}
      </p>
      <h2 className="mt-0.5 text-balance text-xl font-extrabold leading-tight text-foreground break-words">
        {c.headline}
      </h2>
      <p className="mt-1 text-sm text-muted-foreground break-words">
        Запрос: <span className="text-foreground">«{c.query}»</span>
      </p>
      {c.summary && <p className="mt-1 text-sm leading-relaxed text-muted-foreground text-pretty">{c.summary}</p>}
      {children}
    </div>
  )
}

export function Results({
  seance,
  scroller,
  renderAfter,
  onPick,
}: {
  seance: Seance
  scroller: HTMLElement | null
  renderAfter?: (index: number) => ReactNode
  onPick: (q: string) => void
}) {
  const { active, state, loading, hasMore, loadMore, dispatch } = seance
  const sentinel = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    const el = sentinel.current
    if (!el || !scroller || !hasMore || loading) return
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) loadMore()
      },
      { root: scroller, rootMargin: '0px 0px 160px 0px' },
    )
    io.observe(el)
    return () => io.disconnect()
  }, [scroller, hasMore, loading, loadMore, active?.shown, active?.id])

  if (!active) return null
  if (active.kind === 'empty') {
    return (
      <EmptyState
        query={active.query}
        onPick={onPick}
        onBack={active.parentId ? () => dispatch({ type: 'back' }) : undefined}
        backLabel={active.parentId ? `Вернуться к подборке «${seance.parent?.query}»` : undefined}
      />
    )
  }
  const films = visibleFilms(active, state.longTitle)
  return (
    <div>
      <ol className="flex flex-col gap-3" aria-label="Фильмы подборки">
        {films.map((f, i) => (
          <li key={f.id + i}>
            <MovieCard film={f} index={i} />
            {renderAfter?.(i) ? <div className="mt-3">{renderAfter(i)}</div> : null}
          </li>
        ))}
      </ol>
      <div ref={sentinel} className="flex h-14 items-center justify-center text-sm text-muted-foreground" aria-live="polite">
        {loading ? (
          <span className="inline-flex items-center gap-2">
            <Loader2 className="size-4 animate-spin" aria-hidden="true" />
            Подгружаю фильмы…
          </span>
        ) : hasMore ? (
          <span>Прокрутите — появятся ещё</span>
        ) : active.pool.length ? (
          <span>Это всё из демо-каталога</span>
        ) : null}
      </div>
    </div>
  )
}

export function QuestionBlock({
  seance,
  compact,
  onAnswered,
}: {
  seance: Seance
  compact?: boolean
  onAnswered?: () => void
}) {
  const { active, dispatch } = seance
  if (!active?.question) return null
  const q = active.question
  if (active.answer === 'skipped') {
    return (
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-muted-foreground">
        <span>Вопрос агента пропущен.</span>
        {q.options.map((o) => (
          <button
            key={o.id}
            type="button"
            onClick={() => {
              dispatch({ type: 'answer', option: o.id })
              onAnswered?.()
            }}
            className="min-h-9 font-semibold text-accent-text hover:underline"
          >
            {o.label}
          </button>
        ))}
      </div>
    )
  }
  if (active.answer) {
    const label = q.options.find((o) => o.id === active.answer)?.label
    return (
      <p className="flex items-center gap-2 text-sm text-muted-foreground">
        <AgentMark />
        <span>
          Вы ответили: <span className="font-semibold text-foreground">{label}</span>
        </span>
      </p>
    )
  }
  return (
    <div className={cn('rounded-2xl border border-primary/40 bg-primary/10', compact ? 'p-2.5' : 'p-3')}>
      <div className="flex items-start gap-2">
        <AgentMark />
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold text-foreground text-pretty">{q.text}</p>
          <p className="text-xs text-muted-foreground">Необязательно: можно просто листать подборку</p>
          <div className="mt-2 flex flex-wrap gap-2">
            {q.options.map((o) => (
              <button
                key={o.id}
                type="button"
                onClick={() => {
                  dispatch({ type: 'answer', option: o.id })
                  onAnswered?.()
                }}
                className="min-h-9 rounded-full bg-primary px-3.5 text-sm font-semibold text-primary-foreground transition-colors hover:bg-primary/90"
              >
                {o.label}
              </button>
            ))}
            <button
              type="button"
              onClick={() => dispatch({ type: 'skip' })}
              className="min-h-9 rounded-full border border-border px-3.5 text-sm text-muted-foreground transition-colors hover:text-foreground"
            >
              Пропустить
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}

export function MessageList({
  messages,
  onSearchInstead,
}: {
  messages: Message[]
  onSearchInstead: (q: string) => void
}) {
  return (
    <ul className="flex flex-col gap-2" aria-label="Разговор с агентом">
      {messages.map((m) =>
        m.role === 'system' ? (
          <li key={m.id} className="text-center text-xs text-muted-foreground text-pretty">
            {m.text}
          </li>
        ) : (
          <li key={m.id} className={cn('flex flex-col gap-1', m.role === 'user' ? 'items-end' : 'items-start')}>
            <div
              className={cn(
                'max-w-[88%] rounded-2xl px-3 py-2 text-sm leading-relaxed text-pretty break-words',
                m.role === 'user'
                  ? 'rounded-br-md bg-foreground text-background'
                  : 'rounded-bl-md border border-border bg-card text-foreground',
              )}
            >
              {m.text}
            </div>
            {m.suggestSearch && (
              <button
                type="button"
                onClick={() => onSearchInstead(m.suggestSearch!)}
                className="inline-flex min-h-9 items-center gap-1 text-sm font-semibold text-accent-text hover:underline"
              >
                Искать «{m.suggestSearch}» как новый запрос
                <ArrowUpRight className="size-4" aria-hidden="true" />
              </button>
            )}
          </li>
        ),
      )}
    </ul>
  )
}

export function useScrollMemory(el: HTMLElement | null, activeId: string | null) {
  const pos = useRef<Record<string, number>>({})
  useEffect(() => {
    if (!el || !activeId) return
    const onScroll = () => {
      pos.current[activeId] = el.scrollTop
    }
    el.addEventListener('scroll', onScroll, { passive: true })
    return () => el.removeEventListener('scroll', onScroll)
  }, [el, activeId])
  useEffect(() => {
    if (!el || !activeId) return
    el.scrollTo({ top: pos.current[activeId] ?? 0 })
  }, [el, activeId])
}

export function AgentNote({
  messages,
  onSearchInstead,
}: {
  messages: Message[]
  onSearchInstead: (q: string) => void
}) {
  const last = messages[messages.length - 1]
  if (!last || last.role !== 'agent') return null
  return (
    <div className="flex items-start gap-2 rounded-2xl border border-primary/40 bg-primary/10 p-3" role="status">
      <AgentMark />
      <div className="min-w-0">
        <p className="text-xs font-semibold text-accent-text">Агент</p>
        <p className="text-sm leading-relaxed text-foreground text-pretty">{last.text}</p>
        {last.suggestSearch && (
          <button
            type="button"
            onClick={() => onSearchInstead(last.suggestSearch!)}
            className="mt-1 inline-flex min-h-9 items-center gap-1 text-sm font-semibold text-accent-text hover:underline"
          >
            Искать «{last.suggestSearch}» как новый запрос
            <ArrowUpRight className="size-4" aria-hidden="true" />
          </button>
        )}
      </div>
    </div>
  )
}
