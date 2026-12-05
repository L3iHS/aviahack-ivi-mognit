import { useState } from 'react'
import { AgentLine } from '../components/AgentLine'
import { CompactSearch } from '../components/CompactSearch'
import { DetailSheet } from '../components/Evidence'
import { FilmCard, SkeletonCards } from '../components/FilmCard'
import { Landing, ShowMore } from '../components/Landing'
import { useSession } from '../hooks/useSession'

const LINE_AFTER = 4

/** Концепция А: короткая реплика агента встроена в сетку выдачи. */
export function ConceptA() {
  const s = useSession()
  const [filmId, setFilmId] = useState<string | null>(null)

  if (s.status !== 'ready') return <Landing session={s} />

  const film = s.shown.find((f) => f.id === filmId) ?? null
  const askFromDetail = (id: string) => {
    s.openDetail(null)
    setFilmId(id)
    setTimeout(() => {
      document.getElementById('agent-line')?.scrollIntoView({ block: 'center', behavior: 'smooth' })
      document.getElementById('agent-reply')?.focus({ preventScroll: true })
    }, 60)
  }

  const card = (f: (typeof s.shown)[number], i: number) => (
    <FilmCard key={f.id} film={f} index={i >= s.freshFrom ? i - s.freshFrom : 0} onOpen={s.openDetail} active={filmId === f.id} />
  )

  return (
    <div className="mx-auto w-full max-w-6xl px-4 pb-24 pt-4 sm:px-6">
      <header className="mb-6 flex flex-wrap items-center gap-x-4 gap-y-3">
        <div className="min-w-[12rem] flex-1">
          <h2 className="font-display text-xl font-medium leading-snug text-balance sm:text-2xl">{s.result?.title}</h2>
          <ul className="mt-2 flex flex-wrap gap-2">
            {s.result?.conditions.map((c) => <li key={c} className="rounded-full bg-raised px-3 py-1 text-sm">{c}</li>)}
          </ul>
          {s.notice && <p className="mt-2 text-base text-accent" role="status">{s.notice}</p>}
        </div>
        <CompactSearch session={s} />
      </header>

      <div className="grid grid-cols-2 gap-x-4 gap-y-8 lg:grid-cols-4">
        {s.shown.slice(0, LINE_AFTER).map(card)}
        <AgentLine session={s} film={film} onClearFilm={() => setFilmId(null)} />
        {s.shown.slice(LINE_AFTER).map((f, i) => card(f, i + LINE_AFTER))}
        {s.loadingMore && <SkeletonCards count={4} className="contents" />}
      </div>
      <ShowMore session={s} className="mt-10" />

      {s.detail && <DetailSheet film={s.detail} onClose={() => s.openDetail(null)} onAsk={() => askFromDetail(s.detail!.id)} />}
    </div>
  )
}
