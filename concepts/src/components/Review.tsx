import { createContext, useContext, useState, type ReactNode } from 'react'

export type Bg = 'contour' | 'grain' | 'facets'
export type Layout = 'lead' | 'top3'

type Ctx = { bg: Bg; setBg: (b: Bg) => void; layout: Layout; setLayout: (l: Layout) => void }

const ReviewCtx = createContext<Ctx>({ bg: 'contour', setBg: () => {}, layout: 'lead', setLayout: () => {} })

export function ReviewProvider({ children }: { children: ReactNode }) {
  const [bg, setBg] = useState<Bg>('contour')
  const [layout, setLayout] = useState<Layout>('lead')
  return <ReviewCtx.Provider value={{ bg, setBg, layout, setLayout }}>{children}</ReviewCtx.Provider>
}

export const useReview = () => useContext(ReviewCtx)

const bgOptions: { id: Bg; name: string; note: string }[] = [
  { id: 'contour', name: 'Контур', note: 'Тонкие дуги из углов' },
  { id: 'grain', name: 'Зерно', note: 'Точечная сетка и мягкий свет' },
  { id: 'facets', name: 'Грани', note: 'Редкие геометрические формы' },
]

const layoutOptions: { id: Layout; name: string; note: string }[] = [
  { id: 'lead', name: 'Крупное совпадение', note: 'Отдельный первый ряд, сетка со второго результата' },
  { id: 'top3', name: 'Топ-3', note: 'Три фильма в одном ряду, сетка с четвёртого' },
]

/** Спокойный фон за афишей: глубина через контуры, фактуру и редкие формы. */
export function Backdrop() {
  const { bg } = useReview()
  return (
    <div aria-hidden="true" className="pointer-events-none fixed inset-0 -z-10 overflow-hidden">
      {bg === 'contour' && (
        <svg key="contour" className="size-full animate-fade" viewBox="0 0 1440 900" preserveAspectRatio="xMaxYMin slice" fill="none" stroke="white">
          {[200, 320, 440, 560, 680, 800].map((r, i) => (
            <circle key={r} cx="1440" cy="0" r={r} strokeOpacity={0.09 - i * 0.012} />
          ))}
          {[140, 260, 380].map((r, i) => (
            <circle key={r} cx="0" cy="900" r={r} strokeOpacity={0.07 - i * 0.015} />
          ))}
        </svg>
      )}
      {bg === 'grain' && (
        <div key="grain" className="size-full animate-fade">
          <div
            className="absolute inset-0"
            style={{
              backgroundImage: 'radial-gradient(rgb(255 255 255 / 0.12) 1px, transparent 1.2px)',
              backgroundSize: '26px 26px',
              maskImage: 'radial-gradient(ellipse 70% 60% at 85% 10%, black, transparent 75%)',
              WebkitMaskImage: 'radial-gradient(ellipse 70% 60% at 85% 10%, black, transparent 75%)',
            }}
          />
          <div className="absolute inset-0" style={{ background: 'linear-gradient(115deg, transparent 38%, rgb(255 255 255 / 0.035) 50%, transparent 62%)' }} />
        </div>
      )}
      {bg === 'facets' && (
        <svg key="facets" className="size-full animate-fade" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice" fill="none" stroke="white" strokeOpacity="0.09">
          <rect x="1010" y="-120" width="420" height="420" transform="rotate(18 1220 90)" />
          <rect x="1090" y="-40" width="260" height="260" transform="rotate(18 1220 90)" strokeOpacity="0.06" />
          <path d="M-40 760 L260 560 L330 920 Z" />
          <circle cx="1180" cy="760" r="110" strokeOpacity="0.07" />
          <path d="M520 -20 L1000 900" strokeOpacity="0.04" />
        </svg>
      )}
    </div>
  )
}

function Choice<T extends string>({ label, value, onChange, options }: { label: string; value: T; onChange: (v: T) => void; options: { id: T; name: string; note: string }[] }) {
  return (
    <fieldset className="flex flex-col gap-2">
      <legend className="mb-1 text-sm text-muted">{label}</legend>
      {options.map((o) => (
        <label key={o.id} className={`flex cursor-pointer flex-col rounded-xl border px-3 py-2 transition has-[:focus-visible]:ring-1 has-[:focus-visible]:ring-white/40 ${value === o.id ? 'border-white/40 bg-white/[0.08]' : 'border-white/10 hover:border-white/25'}`}>
          <input type="radio" name={label} checked={value === o.id} onChange={() => onChange(o.id)} className="sr-only" />
          <span className="text-base font-medium">{o.name}</span>
          <span className="text-sm text-muted">{o.note}</span>
        </label>
      ))}
    </fieldset>
  )
}

export function ReviewPanel() {
  const { bg, setBg, layout, setLayout } = useReview()
  return (
    <aside aria-label="Панель ревью" className="fixed right-3 top-24 z-[70] flex max-h-[calc(100dvh-7rem)] w-72 animate-pop flex-col gap-5 overflow-y-auto rounded-2xl border border-white/10 bg-surface/95 p-4 shadow-2xl backdrop-blur-xl">
      <Choice label="Верх выдачи" value={layout} onChange={setLayout} options={layoutOptions} />
      <Choice label="Фон афиши" value={bg} onChange={setBg} options={bgOptions} />
    </aside>
  )
}
