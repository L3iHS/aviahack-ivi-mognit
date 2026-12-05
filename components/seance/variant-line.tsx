'use client'

import { useRef, useState } from 'react'
import { Search, Sparkles } from 'lucide-react'
import { EXAMPLES, SUGGESTIONS } from '@/lib/data'
import type { Seance, Target } from '@/lib/engine'
import { cn } from '@/lib/utils'
import {
  AgentNote,
  BackLink,
  Brand,
  CollectionHead,
  Composer,
  QuestionBlock,
  Results,
  useScrollMemory,
  usePhone,
} from './parts'
import { Welcome } from './variant-inline'

export function LineVariant({ seance }: { seance: Seance }) {
  const phone = usePhone()
  const [scroller, setScroller] = useState<HTMLElement | null>(null)
  const [target, setTarget] = useState<Target>('new')
  const [text, setText] = useState('')
  const input = useRef<HTMLInputElement | null>(null)
  const c = seance.active
  useScrollMemory(scroller, seance.state.activeId)

  const canAgent = !!c && c.kind !== 'empty'
  const mode: Target = canAgent ? target : 'new'
  const chips = mode === 'agent' && c ? SUGGESTIONS[c.kind] : c ? [] : EXAMPLES

  const pick = (t: Target) => {
    setTarget(t)
    input.current?.focus({ preventScroll: true })
  }
  const send = () => {
    seance.submit(text, mode)
    setText('')
    if (mode === 'agent') setTarget('new')
  }
  const quick = (s: string) => {
    seance.submit(s, mode)
    if (mode === 'agent') setTarget('new')
  }
  const newSearch = (q: string) => {
    seance.submit(q, 'new')
    setTarget('new')
  }

  return (
    <div className="flex h-full flex-col bg-background">
      <header className="flex shrink-0 items-center justify-between gap-3 border-b border-border px-4 py-3">
        <Brand />
        <p className="text-xs text-muted-foreground">{phone ? 'Демо-данные' : 'Каталог Иви · демонстрационные данные'}</p>
      </header>

      <div ref={setScroller} className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        <main className="mx-auto w-full max-w-3xl px-4 py-4">
          {!c ? (
            <Welcome onPick={newSearch} />
          ) : (
            <div className="flex flex-col gap-3">
              <BackLink seance={seance} />
              <CollectionHead c={c} />
              {c.question && <QuestionBlock seance={seance} compact />}
              <AgentNote
                messages={seance.messages.filter((m) => m.text !== c.question?.text)}
                onSearchInstead={newSearch}
              />
              <Results seance={seance} scroller={scroller} onPick={newSearch} />
            </div>
          )}
        </main>
      </div>

      <div
        className={cn(
          'shrink-0 border-t bg-card px-4 pb-3 pt-2.5',
          mode === 'agent' ? 'border-primary/60' : 'border-border',
        )}
      >
        <div className="mx-auto w-full max-w-3xl">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <div role="group" aria-label="Куда отправить сообщение" className="flex rounded-xl border border-border bg-background p-0.5">
              <button
                type="button"
                aria-pressed={mode === 'new'}
                onClick={() => pick('new')}
                className={cn(
                  'inline-flex min-h-9 items-center gap-1.5 rounded-[10px] px-3 text-sm font-semibold transition-colors',
                  mode === 'new' ? 'bg-foreground text-background' : 'text-muted-foreground hover:text-foreground',
                )}
              >
                <Search className="size-4" aria-hidden="true" />
                Новый поиск
              </button>
              <button
                type="button"
                aria-pressed={mode === 'agent'}
                disabled={!canAgent}
                onClick={() => pick('agent')}
                className={cn(
                  'inline-flex min-h-9 items-center gap-1.5 rounded-[10px] px-3 text-sm font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-40',
                  mode === 'agent' ? 'bg-primary text-primary-foreground' : 'text-muted-foreground hover:text-foreground',
                )}
              >
                <Sparkles className="size-4" aria-hidden="true" />
                Ответить агенту
              </button>
            </div>
            <p id="line-context" aria-live="polite" className="min-w-0 flex-1 basis-48 truncate text-xs text-muted-foreground">
              {mode === 'new' ? (
                <>
                  Отправится как <span className="font-semibold text-foreground">новый поиск</span>
                  {text.trim() ? <> «{text.trim()}»</> : ' по всему каталогу'}
                  {c && ' — текущая подборка сохранится'}
                </>
              ) : (
                <>
                  Отправится <span className="font-semibold text-accent-text">агенту</span> про подборку «{c?.query}»
                </>
              )}
            </p>
          </div>

          {chips.length > 0 && (
            <div className="mt-2 flex gap-2 overflow-x-auto pb-0.5">
              {chips.map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => quick(s)}
                  className={cn(
                    'min-h-9 shrink-0 rounded-full border px-3 text-sm text-foreground transition-colors',
                    mode === 'agent' ? 'border-primary/50 hover:bg-primary/10' : 'border-border hover:border-foreground/50',
                  )}
                >
                  {s.length > 30 ? `${s.slice(0, 28)}…` : s}
                </button>
              ))}
            </div>
          )}

          <div className="mt-2">
            <Composer
              tone={mode === 'agent' ? 'agent' : 'new'}
              inputRef={input}
              label={mode === 'agent' ? 'Ответ агенту про текущую подборку' : 'Новый поиск по каталогу'}
              placeholder={mode === 'agent' ? 'Ответить агенту про эту подборку' : 'Новый поиск: название, фраза, настроение'}
              sendLabel={mode === 'agent' ? 'Ответить' : 'Найти'}
              describedBy="line-context"
              value={text}
              onChange={setText}
              onSend={send}
            />
          </div>
        </div>
      </div>
    </div>
  )
}
