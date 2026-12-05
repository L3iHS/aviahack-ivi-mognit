import { useState } from 'react'
import { CompactSearch } from '../components/CompactSearch'
import { Composer } from '../components/Composer'
import { Evidence } from '../components/Evidence'
import { Poster } from '../components/FilmCard'
import { Landing } from '../components/Landing'
import { MessageBubble, Thinking } from '../components/Thread'
import { useSession } from '../hooks/useSession'

/** Концепция В: разговор начинается с карточки, агент сразу знает тайтл. */
export function ConceptC() {
  const s = useSession()
  const [filmId, setFilmId] = useState<string | null>(null)

  if (s.status !== 'ready') return <Landing session={s} />

  const detail = s.detail
  const film = s.shown.find((f) => f.id === filmId) ?? null
  const discuss = (id: string) => {
    setFilmId(id)
    setTimeout(() => document.getElementById('composer-input')?.focus(), 0)
  }

  return (
    <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col px-4 pt-4 sm:px-6">
      <div className="flex flex-1 flex-col gap-6 pb-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="max-w-[90%] rounded-2xl bg-raised px-4 py-3 text-base">{s.result?.title}</p>
          <CompactSearch session={s} />
        </div>

        <section key={s.runId} className="flex flex-col gap-4" aria-label="Подборка">
          <p className="animate-rise text-lg leading-snug text-pretty">
            Нашёл {s.total} {s.total === 1 ? 'вариант' : 'вариантов'}. Условия: {s.result?.conditions.join(', ').toLowerCase()}.
            {s.notice && <span className="block text-accent">{s.notice}</span>}
          </p>

          <div role="list" className="no-scrollbar -mx-4 flex snap-x snap-mandatory gap-4 overflow-x-auto px-4 pb-2 sm:-mx-6 sm:px-6">
            {s.shown.map((f, i) => (
              <article
                key={f.id}
                role="listitem"
                className="flex w-44 shrink-0 snap-start animate-rise flex-col gap-2 sm:w-52"
                style={{ animationDelay: `${Math.min(i >= s.freshFrom ? i - s.freshFrom : 0, 6) * 80}ms` }}
              >
                <button
                  type="button"
                  onClick={() => s.openDetail(detail?.id === f.id ? null : f.id)}
                  aria-expanded={detail?.id === f.id}
                  aria-label={`${f.title}: почему подходит`}
                  className={`rounded-xl transition hover:-translate-y-1 ${detail?.id === f.id || filmId === f.id ? 'ring-2 ring-accent ring-offset-4 ring-offset-bg' : ''}`}
                >
                  <Poster film={f} />
                </button>
                <h3 className="text-lg font-semibold leading-snug">{f.title}</h3>
                <p className="text-sm text-muted">{f.year} · {f.durationMin} мин</p>
                <p className="text-base leading-snug">{f.reason}</p>
                <button type="button" onClick={() => discuss(f.id)} className="w-fit rounded-full border border-line px-3 py-1.5 text-sm font-medium hover:border-muted">
                  Обсудить
                </button>
              </article>
            ))}
            {s.hasMore && (
              <div className="flex w-44 shrink-0 snap-start items-center sm:w-52">
                <button type="button" onClick={s.showMore} disabled={s.loadingMore} className="aspect-[2/3] w-full rounded-xl border border-dashed border-line px-3 text-base font-semibold transition hover:border-muted disabled:opacity-60">
                  {s.loadingMore ? 'Загружаю…' : `Показать ещё (${s.total - s.shown.length})`}
                </button>
              </div>
            )}
          </div>
          <p className="text-sm text-muted" aria-live="polite">Показано {s.shown.length} из {s.total}</p>

          {detail && (
            <div key={detail.id} className="animate-sheet rounded-2xl border border-line bg-surface p-5">
              <h3 className="mb-3 font-display text-lg font-medium">{detail.title}</h3>
              <Evidence film={detail} onAsk={() => discuss(detail.id)} />
            </div>
          )}
        </section>

        {s.messages.map((m) => <MessageBubble key={m.id} m={m} />)}
        {s.thinking && <Thinking />}
      </div>

      <div className="sticky bottom-0 -mx-4 flex flex-col gap-2 border-t border-line bg-bg/90 px-4 py-3 backdrop-blur sm:-mx-6 sm:px-6">
        {film && (
          <button type="button" onClick={() => setFilmId(null)} className="flex w-fit items-center gap-2 rounded-full border border-line px-3 py-1 text-sm hover:border-muted">
            Разговор о «{film.title}» <span aria-hidden="true">×</span>
            <span className="sr-only">Спрашивать о всей подборке</span>
          </button>
        )}
        <Composer
          id="composer-input"
          busy={s.thinking}
          placeholder={film ? `Спросите про «${film.title}»` : 'Спросите о подборке или уточните условия'}
          button="Спросить"
          hint={film ? 'Агент отвечает про этот фильм. Подборка выше останется.' : undefined}
          onSubmit={(t) => s.ask(t, film?.id ?? null)}
        />
      </div>
    </div>
  )
}
