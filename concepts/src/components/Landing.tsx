import { examples } from '../data/mockApi'
import type { Session } from '../hooks/useSession'
import { Composer } from './Composer'

export function Landing({ session }: { session: Session }) {
  const loading = session.status === 'loading'
  return (
    <section className="mx-auto flex min-h-[70vh] w-full max-w-2xl flex-col justify-center gap-7 px-5 py-12">
      <h1 className="animate-rise font-display text-3xl font-medium leading-tight text-balance sm:text-4xl">
        Что хочется посмотреть?
      </h1>
      <div className="animate-rise" style={{ animationDelay: '80ms' }}>
        <Composer
          id="composer-input"
          autoFocus
          busy={loading}
          placeholder="Что хотите посмотреть?"
          button="Искать"
          hint="Опишите настроение, сюжет или сцену, которую помните."
          onSubmit={session.search}
        />
      </div>
      <div className="flex animate-rise flex-wrap gap-2" style={{ animationDelay: '160ms' }}>
        {examples.map((e) => (
          <button
            key={e}
            type="button"
            disabled={loading}
            onClick={() => session.search(e)}
            className="rounded-full border border-line px-4 py-2 text-left text-base text-muted transition hover:border-muted hover:text-fg"
          >
            {e}
          </button>
        ))}
      </div>
      {loading && <p className="animate-shimmer text-base text-muted" role="status">Ищу по каталогу…</p>}
    </section>
  )
}

export function ShowMore({ session, className = '' }: { session: Session; className?: string }) {
  const { shown, total, hasMore, loadingMore } = session
  return (
    <div className={`flex flex-col items-center gap-2 ${className}`}>
      <p className="text-sm text-muted" aria-live="polite">
        Показано {shown.length} из {total}
      </p>
      {hasMore && (
        <button
          type="button"
          onClick={session.showMore}
          disabled={loadingMore}
          className="rounded-full border border-line px-6 py-3 text-base font-semibold transition hover:border-muted disabled:opacity-60"
        >
          {loadingMore ? 'Загружаю…' : 'Показать ещё'}
        </button>
      )}
    </div>
  )
}
