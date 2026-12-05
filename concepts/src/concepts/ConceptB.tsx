import { useState } from 'react'
import { DetailSheet } from '../components/Detail'
import { SkeletonCards } from '../components/FilmCard'
import { LeadBanner } from '../components/LeadBanner'
import { LeadCard } from '../components/LeadCard'
import { Landing } from '../components/Landing'
import { PosterCell } from '../components/PosterCell'
import { SmartField } from '../components/SmartField'
import { TopCard } from '../components/TopCard'
import { useReview } from '../components/Review'
import { FloatingAssistant } from '../components/FloatingAssistant'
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
  const [field, setField] = useState<'search' | null>(null)

  if (s.status !== 'ready' || !s.result) return <Landing session={s} />

  const top3 = layout === 'top3'
  const [lead, ...rest] = s.shown
  const topThree = s.shown.slice(0, 3)
  const afterTop = s.shown.slice(3)

  return (
    <div className="w-full pb-24">
      <header data-pinned className="sticky top-20 z-40 bg-bg/85 backdrop-blur-md">
        <div className={`${EDGE} flex flex-wrap items-center justify-between gap-x-3 gap-y-2 py-3`}>
          <h2 className="min-w-0 flex-1 truncate font-display text-lg font-semibold sm:text-xl">
            Нашёл {s.total} {plural(s.total)}
          </h2>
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
        <ul className={`${EDGE} flex gap-2 overflow-x-auto pb-3 [scrollbar-width:none]`} aria-label="Условия поиска">
          {s.result.conditions.map((c) => (
            <li key={c} className="shrink-0 rounded-full bg-white/[0.06] px-3 py-1 text-sm text-muted">
              {c}
            </li>
          ))}
        </ul>
      </header>

      {!top3 && lead && <LeadBanner film={lead} onOpen={s.openDetail} />}

      {(s.result.story || s.notice) && (
        <div className={`${EDGE} flex flex-wrap items-center gap-x-3 gap-y-1 pt-4`}>
          {s.result.story && <span className="text-base italic text-fg/80">{s.result.story}</span>}
          {s.notice && (
            <span role="status" className="animate-fade text-sm text-accent">
              {s.notice}
            </span>
          )}
        </div>
      )}

      <div className="h-6" aria-hidden="true" />

      {top3 && topThree.length > 0 && (
        <section aria-label="Лучшие совпадения" className={`${EDGE} mb-10 grid grid-cols-1 items-start gap-6 sm:grid-cols-[1.3fr_1fr_1fr] sm:gap-8`}>
          {topThree.map((f, i) =>
            i === 0 ? (
              <LeadCard key={f.id} film={f} onOpen={s.openDetail} active={s.detail?.id === f.id} />
            ) : (
              <TopCard key={f.id} film={f} rank={i as 1 | 2} onOpen={s.openDetail} active={s.detail?.id === f.id} />
            ),
          )}
        </section>
      )}

      <div className={`${EDGE} grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-[repeat(auto-fill,minmax(11rem,1fr))]`}>
        {(top3 ? afterTop : rest).map((f, i) => (
          <PosterCell key={f.id} film={f} index={Math.max(0, i - s.freshFrom + 3)} onOpen={s.openDetail} active={s.detail?.id === f.id} />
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

      <FloatingAssistant messages={s.messages} thinking={s.thinking} onAsk={(t) => s.ask(t, null)} />

      {s.detail && <DetailSheet film={s.detail} session={s} onClose={() => s.openDetail(null)} />}
    </div>
  )
}
