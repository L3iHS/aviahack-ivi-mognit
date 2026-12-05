import type { ReactNode } from 'react'
import type { Film } from '../data/types'

type Props = {
  film: Film
  onOpen: (id: string) => void
  top?: ReactNode
}

const EDGE = 'px-[clamp(1rem,4vw,4rem)]'

/**
 * Одна высокая композиция: кадр начинается от верха страницы, строка выдачи
 * лежит поверх него и прокручивается вместе с баннером. Текст стоит внизу
 * слева на затемнении, которое растворяется к центру; правая часть кадра
 * остаётся яркой. Нижний край сводится в цвет фона, и сразу идёт сетка.
 */
export function LeadBanner({ film, onOpen, top }: Props) {
  return (
    <section
      aria-label="Лучшее совпадение"
      className="relative isolate flex min-h-[max(34rem,82dvh)] w-full flex-col overflow-x-clip bg-bg md:min-h-[clamp(30rem,62vh,40rem)]"
    >
      <img src={film.poster} alt="" className="absolute inset-0 -z-20 h-full w-full animate-fade object-cover object-[50%_28%]" />

      <button
        type="button"
        onClick={() => onOpen(film.id)}
        aria-label={`${film.title}: подробности`}
        className="absolute inset-0 -z-10 outline-none focus-visible:ring-2 focus-visible:ring-white/60 focus-visible:ring-inset"
      />

      <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 top-0 -z-[5] h-44 bg-gradient-to-b from-bg/60 to-transparent" />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 -z-[5] bg-[radial-gradient(ellipse_90%_85%_at_0%_100%,color-mix(in_oklab,var(--color-bg)_92%,transparent)_0%,color-mix(in_oklab,var(--color-bg)_70%,transparent)_35%,transparent_75%)] md:bg-[radial-gradient(ellipse_62%_95%_at_0%_100%,color-mix(in_oklab,var(--color-bg)_92%,transparent)_0%,color-mix(in_oklab,var(--color-bg)_65%,transparent)_40%,transparent_80%)]"
      />
      <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 bottom-0 -z-[5] h-40 bg-gradient-to-t from-bg from-10% to-transparent md:h-48" />

      {top && <div className="relative z-20">{top}</div>}

      <div className={`pointer-events-none mt-auto flex flex-col gap-2 pb-10 md:gap-3 md:pb-14 ${EDGE}`}>
        <h3 className="max-w-[14ch] font-display text-4xl font-semibold leading-tight text-balance text-white md:max-w-[16ch] md:text-6xl">{film.title}</h3>
        <p className="text-sm text-white/80">
          {film.year} · {film.kind} · {film.durationMin} мин · рейтинг {film.rating}
        </p>
        <p className="max-w-[34rem] text-base leading-relaxed text-pretty text-white/95 md:text-lg">{film.reason}</p>
        <span className="mt-1 inline-flex w-fit rounded-full bg-fg px-5 py-2.5 text-sm font-semibold text-bg">Подробности</span>
      </div>
    </section>
  )
}
