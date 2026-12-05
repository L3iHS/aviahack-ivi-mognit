import { useState } from 'react'
import { DetailSheet } from '../components/Detail'
import { Poster, SkeletonCards } from '../components/FilmCard'
import { Landing } from '../components/Landing'
import { PosterCell } from '../components/PosterCell'
import { useReview } from '../components/Review'
import { SmartField } from '../components/SmartField'
import { TopCard } from '../components/TopCard'
import { BotAvatar } from '../components/Tip'
import { Thread } from '../components/Thread'
import { useSession } from '../hooks/useSession'

const EDGE = 'px-[clamp(1rem,4vw,4rem)]'

function plural(n: number) {
  const m = n % 10
  const h = n % 100
  if (h >= 11 && h <= 14) return 'вариантов'
  if (m === 1) return 'вариант'
  if (m >= 2 && m <= 4) return 'варианта'
  return 'вариантов'
}

export function ConceptB() {
  const s = useSession()
  const { layout } = useReview()
  const [field, setField] = useState<'search' | 'help' | null>(null)

  if (s.status !== 'ready' || !s.result) return <Landing session={s} />

  const lead = s.shown[0]
  const top = s.shown.slice(0, 3)
  const gridStart = layout === 'top3' ? 3 : 1
  const tail = s.shown.slice(gridStart)
  const topCols = top.length === 1 ? 'sm:grid-cols-[minmax(0,22rem)]' : top.length === 2 ? 'sm:grid-cols-[3fr_2fr]' : 'sm:grid-cols-[3fr_2fr_2fr]'

  return (
    <div className="w-full pb-24">
      <header className="sticky top-20 z-40 bg-bg/60 backdrop-blur-md">
        <div className={`${EDGE} flex items-center justify-between gap-3 py-3`}>
          <h2 className="min-w-0 truncate font-display text-lg font-semibold sm:text-xl">
            Нашёл {s.total} {plural(s.total)}
          </h2>
          <div className="flex items-center gap-2">
            <SmartField
              open={field === 'help'}
              onOpenChange={(v) => setField(v ? 'help' : null)}
              label="Помощник"
              icon={<BotAvatar className="size-[42px]" />}
              edgeIcon
              collapsedRem={10.5}
              placeholder="Спросите о подборке"
              submitLabel="Спросить"
              busy={s.thinking}
              onSubmit={(t) => s.ask(t, null)}
              panel={
                (s.messages.length > 0 || s.thinking) && (
                  <div className="mt-2 max-h-[55vh] w-full animate-pop overflow-y-auto rounded-3xl border border-white/10 bg-surface/95 p-4 shadow-2xl backdrop-blur-xl">
                    <Thread messages={s.messages} thinking={s.thinking} />
                  </div>
                )
              }
            />
            <SmartField
              open={field === 'search'}
              onOpenChange={(v) => setField(v ? 'search' : null)}
              label="Новый поиск"
              icon={
                <svg viewBox="0 0 24 24" className="size-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
                  <circle cx="11" cy="11" r="6.5" />
                  <path d="m16 16 4 4" />
                </svg>
              }
              collapsedRem={9.75}
              placeholder="Опишите, что хотите посмотреть"
              submitLabel="Искать"
              onSubmit={(t) => {
                setField(null)
                void s.search(t)
              }}
            />
          </div>
        </div>
      </header>

      <div className={`${EDGE} mb-6 flex flex-wrap items-center gap-x-3 gap-y-2`}>
        {s.result.conditions.map((c) => (
          <span key={c} className="rounded-full bg-white/[0.06] px-3 py-1 text-sm text-muted">
            {c}
          </span>
        ))}
        {s.result.story && <span className="text-base italic text-fg/80">{s.result.story}</span>}
        {s.notice && (
          <span role="status" className="animate-fade text-sm text-accent">
            {s.notice}
          </span>
        )}
      </div>

      {layout === 'lead' && lead && (
        <section aria-label="Лучшее совпадение" className={`${EDGE} mb-10`}>
          <div className="flex min-w-0 items-start gap-5 sm:gap-8">
            <button
              type="button"
              onClick={() => s.openDetail(lead.id)}
              aria-label={`${lead.title}: подробности`}
              className="w-32 shrink-0 rounded-xl transition hover:-translate-y-1 sm:w-48 lg:w-60"
            >
              <Poster film={lead} />
            </button>
            <div className="flex min-w-0 flex-col gap-2 sm:gap-3">
              <p className="text-sm font-medium text-accent">Лучшее совпадение</p>
              <h3 className="font-display text-2xl font-semibold leading-tight text-balance sm:text-4xl">{lead.title}</h3>
              <p className="text-sm text-muted">
                {lead.year} · {lead.kind} · {lead.durationMin} мин
              </p>
              <p className="max-w-prose text-base leading-relaxed text-pretty sm:text-lg">{lead.reason}</p>
              <button
                type="button"
                onClick={() => s.openDetail(lead.id)}
                className="mt-1 w-fit rounded-full bg-fg px-5 py-2.5 text-sm font-semibold text-bg transition hover:brightness-90"
              >
                Подробности
              </button>
            </div>
          </div>
        </section>
      )}

      {layout === 'top3' && top.length > 0 && (
        <section aria-label="Лучшие совпадения" className={`${EDGE} mb-10`}>
          <div className={`grid max-w-[54rem] grid-cols-2 items-start gap-4 sm:gap-5 ${topCols}`}>
            {top.map((f, i) => (
              <TopCard
                key={f.id}
                film={f}
                rank={i as 0 | 1 | 2}
                onOpen={s.openDetail}
                active={s.detail?.id === f.id}
                className={i === 0 ? 'col-span-2 max-w-[20rem] sm:col-span-1 sm:max-w-none' : ''}
              />
            ))}
          </div>
        </section>
      )}

      <div className={`${EDGE} grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-[repeat(auto-fill,minmax(11rem,1fr))]`}>
        {tail.map((f, i) => (
          <PosterCell key={f.id} film={f} index={Math.max(0, i + gridStart - s.freshFrom)} onOpen={s.openDetail} active={s.detail?.id === f.id} />
        ))}
      </div>

      {s.loadingMore && <SkeletonCards count={4} className={`${EDGE} mt-8 grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-[repeat(auto-fill,minmax(11rem,1fr))]`} />}

      <div className="mt-12 flex flex-col items-center gap-3">
        <p className="text-sm text-muted" role="status">
          Показано {s.shown.length} из {s.total}
        </p>
        {s.hasMore && (
          <button
            type="button"
            onClick={() => void s.showMore()}
            disabled={s.loadingMore}
            className="rounded-full border border-white/10 bg-white/[0.06] px-6 py-3 text-base font-medium transition hover:border-white/30 disabled:opacity-50"
          >
            Показать ещё
          </button>
        )}
      </div>

      {s.detail && <DetailSheet film={s.detail} session={s} onClose={() => s.openDetail(null)} />}
    </div>
  )
}
