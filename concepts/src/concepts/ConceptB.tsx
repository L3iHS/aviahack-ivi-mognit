import { useState } from 'react'
import { AskPanel } from '../components/AskPanel'
import { CompactSearch } from '../components/CompactSearch'
import { DetailSheet } from '../components/Evidence'
import { Poster, SkeletonCards } from '../components/FilmCard'
import { Landing, ShowMore } from '../components/Landing'
import { PosterCell } from '../components/PosterCell'
import { useSession } from '../hooks/useSession'

/** Концепция Б: афиша. Поиск сворачивается в шапку, вопрос задаётся из выдачи. */
export function ConceptB() {
  const s = useSession()
  const [askFor, setAskFor] = useState<{ filmId: string | null } | null>(null)

  if (s.status !== 'ready') return <Landing session={s} />

  const [lead, ...rest] = s.shown
  const askFilm = askFor?.filmId ? (s.shown.find((f) => f.id === askFor.filmId) ?? null) : null
  const openAsk = (filmId: string | null) => {
    s.openDetail(null)
    setAskFor({ filmId })
  }

  return (
    <div className="mx-auto w-full max-w-6xl px-4 pb-24 sm:px-6">
      <div className="sticky top-20 z-20 -mx-4 flex flex-wrap items-center gap-x-4 gap-y-2 bg-bg/85 px-4 py-3 backdrop-blur sm:-mx-6 sm:px-6">
        <h2 className="min-w-[12rem] flex-1 font-display text-lg font-medium text-balance">{s.result?.title}</h2>
        <CompactSearch session={s} />
      </div>

      <div key={s.runId} className="mb-8 mt-2 flex animate-rise flex-wrap items-center gap-2">
        {s.result?.conditions.map((c) => (
          <span key={c} className="rounded-full bg-raised px-3 py-1 text-sm">{c}</span>
        ))}
        <button
          type="button"
          onClick={() => openAsk(null)}
          aria-expanded={askFor !== null && !askFor.filmId}
          className="rounded-full border border-line px-4 py-2 text-base font-medium transition hover:border-muted"
        >
          Спросить о подборке
        </button>
        {s.notice && <p className="w-full text-base text-accent" role="status">{s.notice}</p>}
      </div>

      {lead && (
        <section key={`${s.runId}-${lead.id}`} className="mb-12 grid animate-rise gap-6 sm:grid-cols-[minmax(0,18rem)_1fr] sm:gap-10" aria-label="Лучшее совпадение">
          <button type="button" onClick={() => s.openDetail(lead.id)} aria-label={`${lead.title}: подробности`} className="rounded-2xl transition hover:-translate-y-1">
            <Poster film={lead} className="shadow-[0_30px_60px_-20px_rgb(0_0_0/0.9)]" />
          </button>
          <div className="flex flex-col justify-center gap-4">
            <p className="text-sm font-medium text-accent">Лучшее совпадение</p>
            <h3 className="font-display text-2xl font-medium leading-tight text-balance sm:text-4xl">{lead.title}</h3>
            <p className="text-sm text-muted">{lead.year} · {lead.kind} · {lead.durationMin} мин</p>
            <p className="text-xl leading-snug text-pretty">{lead.reason}</p>
            <div className="flex flex-wrap gap-3">
              <button type="button" onClick={() => s.openDetail(lead.id)} className="rounded-full bg-fg px-5 py-3 text-base font-semibold text-bg">
                Подробности
              </button>
              <button type="button" onClick={() => openAsk(lead.id)} className="rounded-full border border-line px-5 py-3 text-base font-medium hover:border-muted">
                Спросить об этом фильме
              </button>
            </div>
          </div>
        </section>
      )}

      <div className="grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-3 lg:grid-cols-5">
        {rest.map((f, i) => (
          <PosterCell key={f.id} film={f} index={i + 1 >= s.freshFrom ? i + 1 - s.freshFrom : 0} onOpen={s.openDetail} />
        ))}
        {s.loadingMore && <SkeletonCards count={5} className="contents" />}
      </div>
      <ShowMore session={s} className="mt-10" />

      {askFor && <AskPanel session={s} film={askFilm} onClose={() => setAskFor(null)} />}
      {s.detail && <DetailSheet film={s.detail} onClose={() => s.openDetail(null)} onAsk={() => openAsk(s.detail!.id)} />}
    </div>
  )
}
