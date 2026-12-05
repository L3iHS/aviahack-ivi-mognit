import type { Film } from '../data/types'

type Props = {
  film: Film
  onOpen: (id: string) => void
}

/**
 * Крупное совпадение: кадр на всю ширину окна сразу под строкой выдачи.
 * Текст стоит в нижнем левом углу на локальном затемнении, нижний край
 * кадра сводится в цвет фона, чтобы сетка начиналась без шва.
 */
export function LeadBanner({ film, onOpen }: Props) {
  return (
    <section aria-label="Лучшее совпадение" className="relative isolate h-[min(34rem,72dvh)] w-full overflow-hidden bg-bg md:h-[clamp(22rem,46vh,32rem)]">
      <img src={film.poster} alt="" className="absolute inset-0 -z-20 h-full w-full animate-fade object-cover object-[50%_22%]" />

      <div aria-hidden="true" className="absolute inset-x-0 bottom-0 -z-10 h-3/5 bg-gradient-to-t from-bg/90 via-bg/45 to-transparent md:h-4/5" />
      <div aria-hidden="true" className="absolute inset-y-0 left-0 -z-10 hidden w-[60%] bg-gradient-to-r from-bg/70 via-bg/25 to-transparent md:block" />
      <div aria-hidden="true" className="absolute inset-x-0 bottom-0 -z-10 h-24 bg-gradient-to-t from-bg from-15% to-transparent md:h-32" />

      <button
        type="button"
        onClick={() => onOpen(film.id)}
        aria-label={`${film.title}: подробности`}
        className="absolute inset-0 outline-none focus-visible:ring-2 focus-visible:ring-white/60 focus-visible:ring-inset"
      />

      <div className="pointer-events-none flex h-full flex-col justify-end gap-2 px-[clamp(1rem,4vw,4rem)] pb-8 md:gap-3 md:pb-10">
        <h3 className="max-w-[14ch] font-display text-3xl font-semibold leading-tight text-balance text-white md:max-w-[16ch] md:text-5xl">{film.title}</h3>
        <p className="text-sm text-white/80">
          {film.year} · {film.kind} · {film.durationMin} мин · рейтинг {film.rating}
        </p>
        <p className="max-w-[34rem] text-base leading-relaxed text-pretty text-white/95 md:text-lg">{film.reason}</p>
        <span className="mt-1 inline-flex w-fit rounded-full bg-fg px-5 py-2.5 text-sm font-semibold text-bg">Подробности</span>
      </div>
    </section>
  )
}
