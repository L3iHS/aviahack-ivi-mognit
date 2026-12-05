import type { Film } from '../data/types'

type Props = {
  film: Film
  onOpen: (id: string) => void
}

/**
 * Крупное совпадение: баннер на всю ширину окна под шапкой.
 * Постер вертикальный, поэтому он стоит у правого края (на телефоне сверху)
 * и сводится в цвет фона; размытая копия постера даёт подложку без пустот.
 */
export function LeadBanner({ film, onOpen }: Props) {
  return (
    <section aria-label="Лучшее совпадение" className="relative isolate h-[34rem] w-full overflow-hidden bg-bg md:h-[clamp(22rem,48vh,30rem)]">
      <img src={film.poster} alt="" aria-hidden="true" className="absolute inset-0 -z-30 h-full w-full scale-125 object-cover opacity-35 blur-3xl" />

      <div className="absolute inset-x-0 top-0 -z-20 h-[68%] md:inset-y-0 md:left-auto md:right-0 md:h-full md:w-[56%]">
        <img src={film.poster} alt="" className="h-full w-full animate-fade object-cover object-[50%_18%] md:object-[50%_22%]" />
      </div>

      <div aria-hidden="true" className="absolute inset-0 -z-10 hidden bg-gradient-to-r from-bg from-38% via-bg/55 via-50% to-transparent to-72% md:block" />
      <div aria-hidden="true" className="absolute inset-0 -z-10 bg-gradient-to-t from-bg from-10% via-bg/70 via-38% to-transparent to-75% md:from-bg md:from-2% md:via-transparent md:via-30% md:to-transparent" />
      <div aria-hidden="true" className="absolute inset-x-0 bottom-0 -z-10 h-16 bg-gradient-to-t from-bg to-transparent" />

      <button
        type="button"
        onClick={() => onOpen(film.id)}
        aria-label={`${film.title}: подробности`}
        className="absolute inset-0 outline-none focus-visible:ring-2 focus-visible:ring-white/60 focus-visible:ring-inset"
      />

      <div className="pointer-events-none flex h-full flex-col justify-end gap-2 px-[clamp(1rem,4vw,4rem)] pb-8 md:justify-center md:gap-3 md:pb-12">
        <p className="text-sm font-medium text-accent">Лучшее совпадение</p>
        <h3 className="max-w-[14ch] font-display text-3xl font-semibold leading-tight text-balance text-white md:max-w-[16ch] md:text-5xl">{film.title}</h3>
        <p className="text-sm text-white/75">
          {film.year} · {film.kind} · {film.durationMin} мин · рейтинг {film.rating}
        </p>
        <p className="max-w-[34rem] text-base leading-relaxed text-pretty text-white/95 md:max-w-[min(34rem,42%)] md:text-lg">{film.reason}</p>
        <span className="mt-1 inline-flex w-fit rounded-full bg-fg px-5 py-2.5 text-sm font-semibold text-bg">Подробности</span>
      </div>
    </section>
  )
}
