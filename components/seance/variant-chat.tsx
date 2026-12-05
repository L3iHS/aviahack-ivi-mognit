'use client'

import { useEffect, useRef, useState } from 'react'
import { MessageCircle, X } from 'lucide-react'
import { SUGGESTIONS } from '@/lib/data'
import type { Seance } from '@/lib/engine'
import { cn } from '@/lib/utils'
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
import { Welcome } from './variant-inline'

export function ChatVariant({ seance }: { seance: Seance }) {
  const phone = usePhone()
  const [scroller, setScroller] = useState<HTMLElement | null>(null)
  const [open, setOpen] = useState(!phone)
  const [search, setSearch] = useState('')
  const [reply, setReply] = useState('')
  const trigger = useRef<HTMLButtonElement | null>(null)
  const chatInput = useRef<HTMLInputElement | null>(null)
  const logEnd = useRef<HTMLDivElement | null>(null)
  const savedTop = useRef(0)
  const c = seance.active
  useScrollMemory(scroller, seance.state.activeId)

  useEffect(() => {
    setOpen(!phone)
  }, [phone])

  const lastId = seance.messages[seance.messages.length - 1]?.id
  useEffect(() => {
    if (open && lastId) logEnd.current?.scrollIntoView({ block: 'nearest' })
  }, [lastId, open])

  const openChat = () => {
    savedTop.current = scroller?.scrollTop ?? 0
    setOpen(true)
    requestAnimationFrame(() => chatInput.current?.focus({ preventScroll: true }))
  }
  const closeChat = () => {
    setOpen(false)
    requestAnimationFrame(() => {
      scroller?.scrollTo({ top: savedTop.current })
      trigger.current?.focus({ preventScroll: true })
    })
  }

  const newSearch = (text: string) => seance.submit(text, 'new')
  const pending = !!c?.question && !c.answer
  const sheetPhone = phone && open
  const talk = seance.messages

  const chat = c && (
    <aside
      role={phone ? 'dialog' : 'complementary'}
      aria-label={`Чат с агентом про подборку «${c.query}»`}
      onKeyDown={(e) => {
        if (e.key === 'Escape') {
          e.stopPropagation()
          closeChat()
        }
      }}
      className={cn(
        'flex flex-col bg-card',
        phone
          ? 'absolute inset-x-0 bottom-0 z-10 h-[58%] rounded-t-3xl border-t border-primary/40 shadow-[0_-12px_32px_rgba(0,0,0,0.6)]'
          : 'h-full w-[360px] shrink-0 border-l border-border',
      )}
    >
      {phone && <div className="mx-auto mt-2 h-1 w-10 rounded-full bg-border" aria-hidden="true" />}
      <div className="flex items-start gap-2 border-b border-border px-4 py-3">
        <AgentMark className="mt-0.5" />
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold">Чат с агентом</p>
          <p className="truncate text-xs text-muted-foreground">Про подборку «{c.query}»</p>
        </div>
        <button
          type="button"
          onClick={closeChat}
          aria-label="Закрыть чат"
          className="flex size-9 shrink-0 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-background hover:text-foreground"
        >
          <X className="size-5" aria-hidden="true" />
        </button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3">
        <div className="flex flex-col gap-3">
          <MessageList messages={talk.filter((m) => !(m.role === 'agent' && m.text === c.question?.text))} onSearchInstead={newSearch} />
          {c.question && <QuestionBlock seance={seance} compact />}
          <div ref={logEnd} />
        </div>
      </div>
      <div className="border-t border-border p-3">
        {SUGGESTIONS[c.kind].length > 0 && (
          <div className="mb-2 flex flex-wrap gap-2">
            {SUGGESTIONS[c.kind].map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => seance.submit(s, 'agent')}
                className="min-h-9 rounded-full border border-primary/50 px-3 text-sm text-foreground transition-colors hover:bg-primary/10"
              >
                {s}
              </button>
            ))}
          </div>
        )}
        <Composer
          size="sm"
          tone="agent"
          inputRef={chatInput}
          label="Сообщение агенту"
          placeholder="Ответить агенту"
          sendLabel="Ответить"
          value={reply}
          onChange={setReply}
          disabled={c.kind === 'empty'}
          onSend={() => {
            seance.submit(reply, 'agent')
            setReply('')
          }}
        />
      </div>
    </aside>
  )

  return (
    <div className={cn('relative flex h-full bg-background', phone ? 'flex-col' : 'flex-row')}>
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <header className="shrink-0 border-b border-border px-4 pb-3 pt-4">
          <div className="flex items-center justify-between gap-3">
            <Brand />
            {c && !phone && !open && (
              <button
                ref={trigger}
                type="button"
                onClick={openChat}
                className="inline-flex min-h-9 items-center gap-2 rounded-full border border-primary/50 px-3 text-sm font-semibold text-foreground hover:bg-primary/10"
              >
                <MessageCircle className="size-4 text-accent-text" aria-hidden="true" />
                Открыть чат с агентом
                {pending && <span className="size-2 rounded-full bg-primary" aria-label="есть вопрос" />}
              </button>
            )}
          </div>
          <div className="mt-3">
            <Composer
              tone="new"
              label="Новый поиск по каталогу"
              placeholder="Новый поиск: название, фраза, настроение"
              sendLabel="Найти"
              value={search}
              onChange={setSearch}
              onSend={() => {
                newSearch(search)
                setSearch('')
              }}
            />
          </div>
        </header>

        <div ref={setScroller} className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
          <main className={cn('mx-auto w-full max-w-3xl px-4 py-4', sheetPhone ? 'pb-[62%]' : phone && c ? 'pb-24' : '')}>
            {!c ? (
              <Welcome onPick={newSearch} />
            ) : (
              <div className="flex flex-col gap-3">
                <BackLink seance={seance} />
                <CollectionHead c={c} />
                {pending && !open && (
                  <div>
                    <QuestionBlock seance={seance} compact onAnswered={() => undefined} />
                    <button
                      type="button"
                      onClick={openChat}
                      className="mt-2 min-h-9 text-sm font-semibold text-accent-text hover:underline"
                    >
                      Ответить в чате
                    </button>
                  </div>
                )}
                <Results seance={seance} scroller={scroller} onPick={newSearch} />
              </div>
            )}
          </main>
        </div>

        {phone && c && !open && (
          <div className="absolute inset-x-3 bottom-3 z-10">
            <button
              ref={trigger}
              type="button"
              onClick={openChat}
              className="flex min-h-12 w-full items-center gap-3 rounded-2xl border border-primary/60 bg-card px-4 text-left shadow-[0_8px_24px_rgba(0,0,0,0.6)]"
            >
              <AgentMark />
              <span className="min-w-0 flex-1">
                <span className="block text-sm font-semibold">Спросить агента про подборку</span>
                <span className="block truncate text-xs text-muted-foreground">«{c.query}»</span>
              </span>
              {pending && <span className="rounded-full bg-primary px-2 py-0.5 text-xs font-bold text-primary-foreground">1</span>}
            </button>
          </div>
        )}
      </div>
      {open && chat}
    </div>
  )
}
