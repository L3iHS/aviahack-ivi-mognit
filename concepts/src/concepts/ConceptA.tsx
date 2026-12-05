import { useState } from 'react'
import { Composer } from '../components/Composer'
import { DetailSheet } from '../components/Evidence'
import { FilmCard, SkeletonCards } from '../components/FilmCard'
import { Landing, ShowMore } from '../components/Landing'
import { Thread } from '../components/Thread'
import { useSession } from '../hooks/useSession'

/** Концепция А: витрина слева, постоянная панель агента справа. */
export function ConceptA() {
  const s = useSession()
  const [dockOpen, setDockOpen] = useState(false)

  if (s.status !== 'ready') return <Landing session={s} />

  const ask = (id: string | null) => {
    s.openDetail(null)
    s.askAbout(id)
    setDockOpen(true)
  }

  return (
    <div className="mx-auto flex w-full max-w-[1400px] flex-1 lg:h-[calc(100dvh-5rem)] lg:min-h-0">
      <section className="min-w-0 flex-1 px-4 pb-28 pt-4 sm:px-6 lg:overflow-y-auto lg:pb-10" aria-label="Подборка">
        <header key={s.runId} className="mb-6 flex animate-rise flex-col gap-2">
          <h2 className="font-display text-xl font-medium leading-snug text-balance sm:text-2xl">
            {s.result?.title}
          </h2>
          <ul className="flex flex-wrap gap-2">
            {s.result?.conditions.map((c) => (
              <li key={c} className="rounded-full bg-raised px-3 py-1 text-sm">{c}</li>
            ))}
          </ul>
          {s.notice && <p className="text-base text-accent" role="status">{s.notice}</p>}
        </header>
        <div key={s.runId} className="grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-3 xl:grid-cols-4">
          {s.shown.map((f, i) => (
            <FilmCard
              key={f.id}
              film={f}
              index={i >= s.freshFrom ? i - s.freshFrom : 0}
              onOpen={s.openDetail}
              onAsk={ask}
              active={s.target.kind === 'film' && s.target.id === f.id}
            />
          ))}
          {s.loadingMore && <SkeletonCards count={3} className="contents" />}
        </div>
        <ShowMore session={s} className="mt-10" />
      </section>

      {/* Панель агента: на телефоне выезжает снизу */}
      <aside
        className={`fixed inset-x-0 bottom-0 z-40 flex flex-col gap-3 border-t border-line bg-surface p-4 transition-[max-height] duration-300 lg:static lg:max-h-none lg:w-96 lg:shrink-0 lg:border-l lg:border-t-0 lg:bg-surface/60 ${dockOpen ? 'max-h-[75dvh]' : 'max-h-[9.5rem]'} lg:max-h-none`}
        aria-label="Агент"
      >
        <button
          type="button"
          onClick={() => setDockOpen((v) => !v)}
          className="flex items-center justify-between text-left lg:pointer-events-none"
          aria-expanded={dockOpen}
        >
          <span className="font-display text-base">Спросить про подборку</span>
          <span className="text-sm text-muted lg:hidden">{dockOpen ? 'Свернуть' : 'Развернуть'}</span>
        </button>
        <Thread
          messages={s.messages}
          thinking={s.thinking}
          empty="Спросите, с чего начать, или попросите уточнить условия."
          className={`min-h-0 flex-1 overflow-y-auto ${dockOpen ? '' : 'hidden lg:flex'}`}
        />
        <Composer session={s} />
      </aside>

      {s.detail && (
        <DetailSheet film={s.detail} onClose={() => s.openDetail(null)} onAsk={() => ask(s.detail!.id)} />
      )}
    </div>
  )
}
