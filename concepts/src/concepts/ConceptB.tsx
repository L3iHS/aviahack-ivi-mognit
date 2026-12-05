import { useState } from 'react'
import { Composer } from '../components/Composer'
import { DetailSheet } from '../components/Evidence'
import { FilmCard, Poster, SkeletonCards } from '../components/FilmCard'
import { Landing, ShowMore } from '../components/Landing'
import { MessageBubble, Thinking } from '../components/Thread'
import { useSession } from '../hooks/useSession'

/** Концепция Б: афиша с главным постером, агент — плавающая строка внизу. */
export function ConceptB() {
  const s = useSession()
  const [peekOpen, setPeekOpen] = useState(true)

  if (s.status !== 'ready') return <Landing session={s} />

  const [lead, ...rest] = s.shown
  const last = s.messages.slice(-2)

  const ask = (id: string | null) => {
    s.openDetail(null)
    s.askAbout(id)
    setPeekOpen(true)
  }

  return (
    <div className="mx-auto w-full max-w-6xl px-4 pb-72 pt-4 sm:px-6">
      <header key={s.runId} className="mb-6 flex animate-rise flex-wrap items-center gap-2">
        <h2 className="mr-2 font-display text-lg font-medium text-balance">{s.result?.title}</h2>
        {s.result?.conditions.map((c) => (
          <span key={c} className="rounded-full bg-raised px-3 py-1 text-sm">{c}</span>
        ))}
        {s.notice && <p className="w-full text-base text-accent" role="status">{s.notice}</p>}
      </header>

      {lead && (
        <section key={`${s.runId}-${lead.id}`} className="mb-12 grid animate-rise gap-6 sm:grid-cols-[minmax(0,18rem)_1fr] sm:gap-10" aria-label="Лучшее совпадение">
          <button type="button" onClick={() => s.openDetail(lead.id)} aria-label={`${lead.title}: почему подходит`} className="rounded-2xl transition hover:-translate-y-1">
            <Poster film={lead} className="shadow-[0_30px_60px_-20px_rgb(0_0_0/0.9)]" />
          </button>
          <div className="flex flex-col justify-center gap-4">
            <p className="text-sm font-medium text-accent">Лучшее совпадение</p>
            <h3 className="font-display text-2xl font-medium leading-tight text-balance sm:text-4xl">{lead.title}</h3>
            <p className="text-sm text-muted">{lead.year} · {lead.kind} · {lead.durationMin} мин</p>
            <p className="text-xl leading-snug text-pretty">{lead.reason}</p>
            <div className="flex flex-wrap gap-3">
              <button type="button" onClick={() => s.openDetail(lead.id)} className="rounded-full bg-fg px-5 py-3 text-base font-semibold text-bg">
                Почему подходит
              </button>
              <button type="button" onClick={() => ask(lead.id)} className="rounded-full border border-line px-5 py-3 text-base font-medium hover:border-muted">
                Спросить
              </button>
            </div>
          </div>
        </section>
      )}

      <div key={s.runId} className="grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-3 lg:grid-cols-5">
        {rest.map((f, i) => (
          <FilmCard
            key={f.id}
            film={f}
            index={i + 1 >= s.freshFrom ? i + 1 - s.freshFrom : 0}
            onOpen={s.openDetail}
            onAsk={ask}
            titleClass="text-lg"
            active={s.target.kind === 'film' && s.target.id === f.id}
          />
        ))}
        {s.loadingMore && <SkeletonCards count={5} className="contents" />}
      </div>
      <ShowMore session={s} className="mt-10" />

      {/* Плавающий агент: ответ всплывает над строкой ввода */}
      <div className="fixed inset-x-0 bottom-0 z-40 px-3 pb-3 sm:px-6">
        <div className="mx-auto flex max-w-3xl flex-col gap-3">
          {(last.length > 0 || s.thinking) && peekOpen && (
            <div className="flex max-h-[38dvh] animate-sheet flex-col gap-3 overflow-y-auto rounded-2xl border border-line bg-surface/95 p-4 shadow-2xl backdrop-blur" aria-live="polite">
              <button type="button" onClick={() => setPeekOpen(false)} className="ml-auto text-sm text-muted hover:text-fg">
                Скрыть ответ
              </button>
              {last.map((m) => <MessageBubble key={m.id} m={m} />)}
              {s.thinking && <Thinking />}
            </div>
          )}
          {!peekOpen && last.length > 0 && (
            <button type="button" onClick={() => setPeekOpen(true)} className="w-fit rounded-full border border-line bg-surface px-4 py-2 text-sm">
              Показать ответ агента
            </button>
          )}
          <div className="rounded-3xl border border-line bg-surface/95 p-3 shadow-2xl backdrop-blur">
            <Composer session={s} />
          </div>
        </div>
      </div>

      {s.detail && <DetailSheet film={s.detail} onClose={() => s.openDetail(null)} onAsk={() => ask(s.detail!.id)} />}
    </div>
  )
}
