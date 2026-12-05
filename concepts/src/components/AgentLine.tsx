import type { Film } from '../data/types'
import type { Session } from '../hooks/useSession'
import { Composer } from './Composer'
import { Thinking } from './Thread'

const quick = ['С чего начать?', 'Только короче 100 минут']

/** Реплика агента прямо в выдаче: быстрые ответы и свободный ввод. */
export function AgentLine({ session, film, onClearFilm }: { session: Session; film: Film | null; onClearFilm: () => void }) {
  const last = session.messages.slice(-2)
  const reply = last.find((m) => m.role === 'agent')
  const userMsg = last.find((m) => m.role === 'user')

  return (
    <aside id="agent-line" aria-label="Реплика агента" className="col-span-full flex flex-col gap-3 rounded-3xl bg-surface p-5">
      <p className="text-sm font-medium text-accent">Сеанс</p>
      {userMsg && <p className="text-sm text-muted">{userMsg.scope}: {userMsg.text}</p>}
      <p className="text-lg leading-snug text-pretty" aria-live="polite">
        {reply
          ? reply.text
          : `Нашёл ${session.total}. Подсказать, с чего начать, или уточнить условия?`}
        {reply?.source && (
          <a href={reply.source.url} target="_blank" rel="noreferrer" className="mt-1 block text-sm font-medium text-accent underline-offset-4 hover:underline">
            Источник: {reply.source.label}
          </a>
        )}
      </p>
      {session.thinking && <Thinking />}
      {film ? (
        <button type="button" onClick={onClearFilm} className="flex w-fit items-center gap-2 rounded-full border border-line px-3 py-1 text-sm hover:border-muted">
          Вопрос о «{film.title}» <span aria-hidden="true">×</span>
          <span className="sr-only">Спрашивать о всей подборке</span>
        </button>
      ) : (
        <div className="flex flex-wrap gap-2">
          {quick.map((q) => (
            <button key={q} type="button" disabled={session.thinking} onClick={() => session.ask(q, null)} className="rounded-full border border-line px-4 py-2 text-base transition hover:border-muted disabled:opacity-50">
              {q}
            </button>
          ))}
        </div>
      )}
      <Composer
        id="agent-reply"
        busy={session.thinking}
        placeholder={film ? `Спросите про «${film.title}»` : 'Ответить своими словами…'}
        button="Ответить"
        onSubmit={(t) => session.ask(t, film?.id ?? null)}
      />
    </aside>
  )
}
