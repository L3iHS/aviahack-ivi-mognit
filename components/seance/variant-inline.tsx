'use client'

import { useEffect, useRef, useState } from 'react'
import { SUGGESTIONS, EXAMPLES } from '@/lib/data'
import type { Seance } from '@/lib/engine'
import {
  AgentMark,
  BackLink,
  Brand,
  CollectionHead,
  Composer,
  MessageList,
  QuestionBlock,
  Results,
  useScrollMemory,
  usePhone,
} from './parts'

export function InlineVariant({ seance }: { seance: Seance }) {
  const phone = usePhone()
  const [scroller, setScroller] = useState<HTMLElement | null>(null)
  const [search, setSearch] = useState('')
  const [reply, setReply] = useState('')
  const logEnd = useRef<HTMLDivElement | null>(null)
  const c = seance.active
  useScrollMemory(scroller, seance.state.activeId)

  const talk = seance.messages.filter((m) => m.role !== 'system')
  const lastId = talk[talk.length - 1]?.id
  useEffect(() => {
    if (lastId) logEnd.current?.scrollIntoView({ block: 'nearest' })
  }, [lastId])

  const newSearch = (text: string) => seance.submit(text, 'new')
  const sendReply = (text: string) => seance.submit(text, 'agent')

  return (
    <div className="flex h-full flex-col bg-background">
      <header className="shrink-0 border-b border-border px-4 pb-3 pt-4">
        <div className="flex items-center justify-between gap-3">
          <Brand />
          <p className="hidden text-xs text-muted-foreground sm:block">Каталог Иви · демонстрационные данные</p>
        </div>
        <div className="mt-3">
          <p id="inline-new-hint" className="mb-1.5 text-xs font-semibold text-foreground">
            Новый поиск <span className="font-normal text-muted-foreground">— начнёт отдельную подборку</span>
          </p>
          <Composer
            tone="new"
            label="Новый поиск по каталогу"
            placeholder="Название, фраза из фильма или настроение"
            sendLabel="Найти"
            value={search}
            onChange={setSearch}
            describedBy="inline-new-hint"
            onSend={() => {
              newSearch(search)
              setSearch('')
            }}
          />
        </div>
      </header>

      <div ref={setScroller} className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        <main className="mx-auto w-full max-w-3xl px-4 py-4">
          {!c ? (
            <Welcome onPick={newSearch} />
          ) : (
            <div className="flex flex-col gap-3">
              <BackLink seance={seance} />
              <section
                aria-label={`Подборка «${c.query}»`}
                className="rounded-3xl border border-primary/30 bg-primary/[0.04] p-3 sm:p-4"
              >
                <CollectionHead c={c} />

                {c.kind !== 'empty' && (
                  <div className="mt-4 rounded-2xl border border-primary/40 bg-card p-3">
                    <div className="flex items-center gap-2">
                      <AgentMark />
                      <p id="inline-agent-hint" className="text-sm font-semibold text-foreground">
                        Агент <span className="font-normal text-muted-foreground">— отвечает про эту подборку</span>
                      </p>
                    </div>
                    {talk.length > 0 && (
                      <div className="mt-3 max-h-40 overflow-y-auto">
                        <MessageList messages={talk} onSearchInstead={newSearch} />
                        <div ref={logEnd} />
                      </div>
                    )}
                    {SUGGESTIONS[c.kind].length > 0 && (
                      <div className="mt-3 flex flex-wrap gap-2">
                        {SUGGESTIONS[c.kind].map((s) => (
                          <button
                            key={s}
                            type="button"
                            onClick={() => sendReply(s)}
                            className="min-h-9 rounded-full border border-primary/50 px-3 text-sm text-foreground transition-colors hover:bg-primary/10"
                          >
                            {s}
                          </button>
                        ))}
                      </div>
                    )}
                    <div className="mt-3">
                      <Composer
                        size="sm"
                        tone="agent"
                        label={`Ответить агенту про подборку «${c.query}»`}
                        placeholder={phone ? 'Ответить агенту…' : 'Ответить агенту про эту подборку'}
                        sendLabel="Ответить"
                        value={reply}
                        onChange={setReply}
                        describedBy="inline-agent-hint"
                        onSend={() => {
                          sendReply(reply)
                          setReply('')
                        }}
                      />
                    </div>
                  </div>
                )}

                <div className="mt-4">
                  <Results
                    seance={seance}
                    scroller={scroller}
                    onPick={newSearch}
                    renderAfter={(i) => (i === 1 && c.question ? <QuestionBlock seance={seance} /> : null)}
                  />
                </div>
              </section>
            </div>
          )}
        </main>
      </div>
    </div>
  )
}

export function Welcome({ onPick }: { onPick: (q: string) => void }) {
  return (
    <div className="px-1 py-6 text-center">
      <h2 className="text-balance text-2xl font-bold leading-tight sm:text-4xl">
        Опишите вечер — <span className="text-accent-text">мы подберём кино</span>
      </h2>
      <p className="mx-auto mt-3 max-w-md text-sm leading-relaxed text-muted-foreground text-pretty">
        Название, актёр, сцена или настроение — просто напишите, как есть. Выберите пример, чтобы пройти сценарий.
      </p>
      <div className="mt-6 flex flex-wrap justify-center gap-2">
        {EXAMPLES.map((e) => (
          <button
            key={e}
            type="button"
            onClick={() => onPick(e)}
            className="min-h-11 rounded-full border border-border bg-card/60 px-4 py-2 text-left text-sm text-foreground transition-colors hover:border-primary/70"
          >
            {e}
          </button>
        ))}
      </div>
    </div>
  )
}
