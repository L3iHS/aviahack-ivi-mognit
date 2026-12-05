'use client'

import { useEffect, useRef, useState, type ReactNode } from 'react'
import { useSeance, type Seance } from '@/lib/engine'
import { cn } from '@/lib/utils'
import { LayoutContext } from '@/components/seance/parts'
import { InlineVariant } from '@/components/seance/variant-inline'
import { ChatVariant } from '@/components/seance/variant-chat'
import { LineVariant } from '@/components/seance/variant-line'

type VariantId = 'inline' | 'chat' | 'line'
const VARIANTS: { id: VariantId; name: string; note: string }[] = [
  { id: 'inline', name: 'А · Среди карточек', note: 'Агент живёт внутри подборки, поиск — отдельно сверху' },
  { id: 'chat', name: 'Б · Компактный чат', note: 'Справа на десктопе, выдвижная панель на телефоне' },
  { id: 'line', name: 'В · Одна строка', note: 'Один ввод с явным переключателем адресата' },
]

const WIDTHS = [390, 1440] as const

const SCENARIOS: { id: string; label: string; run: (s: Seance) => void }[] = [
  { id: 's1', label: '1 · «не брат ты мне»', run: (s) => { s.dispatch({ type: 'reset' }); s.dispatch({ type: 'search', text: 'не брат ты мне' }) } },
  { id: 's2a', label: '2а · Новый поиск «Брат»', run: (s) => { s.dispatch({ type: 'reset' }); s.dispatch({ type: 'search', text: 'не брат ты мне' }); s.dispatch({ type: 'search', text: 'Брат' }) } },
  { id: 's2b', label: '2б · «Проверь в “Брате”»', run: (s) => { s.dispatch({ type: 'reset' }); s.dispatch({ type: 'search', text: 'не брат ты мне' }); s.dispatch({ type: 'reply', text: 'Проверь в «Брате»' }) } },
  { id: 's3a', label: '3а · Экзамен, до ответа', run: (s) => { s.dispatch({ type: 'reset' }); s.dispatch({ type: 'search', text: 'Сдал последний экзамен, наконец добрался домой' }) } },
  { id: 's3b', label: '3б · «Хочу выдохнуть»', run: (s) => { s.dispatch({ type: 'reset' }); s.dispatch({ type: 'search', text: 'Сдал последний экзамен, наконец добрался домой' }); s.dispatch({ type: 'answer', option: 'calm' }) } },
  { id: 's3c', label: '3в · Вопрос пропущен', run: (s) => { s.dispatch({ type: 'reset' }); s.dispatch({ type: 'search', text: 'Сдал последний экзамен, наконец добрался домой' }); s.dispatch({ type: 'skip' }) } },
  { id: 'empty', label: 'Пустая выдача', run: (s) => { s.dispatch({ type: 'reset' }); s.dispatch({ type: 'search', text: 'не брат ты мне' }); s.dispatch({ type: 'search', text: 'зелёный слон на луне' }) } },
  { id: 'reset', label: 'Сбросить', run: (s) => s.dispatch({ type: 'reset' }) },
]

function Segmented<T extends string | number>({
  label,
  value,
  options,
  onChange,
}: {
  label: string
  value: T
  options: { id: T; label: ReactNode }[]
  onChange: (v: T) => void
}) {
  return (
    <div role="radiogroup" aria-label={label} className="flex rounded-xl border border-border bg-card p-0.5">
      {options.map((o) => (
        <button
          key={String(o.id)}
          type="button"
          role="radio"
          aria-checked={value === o.id}
          onClick={() => onChange(o.id)}
          className={cn(
            'min-h-9 rounded-[10px] px-3 text-sm font-semibold transition-colors',
            value === o.id ? 'bg-primary text-primary-foreground' : 'text-muted-foreground hover:text-foreground',
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Prototype() {
  const seance = useSeance()
  const [variant, setVariant] = useState<VariantId>('inline')
  const [width, setWidth] = useState<(typeof WIDTHS)[number]>(1440)
  const [scenario, setScenario] = useState<string | null>(null)
  const stage = useRef<HTMLDivElement | null>(null)
  const [avail, setAvail] = useState(1200)

  useEffect(() => {
    const el = stage.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => setAvail(e.contentRect.width))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const scale = Math.min(1, avail / width)
  const height = width < 700 ? 780 : 860
  const info = VARIANTS.find((v) => v.id === variant)!

  return (
    <section aria-labelledby="proto-title" className="flex flex-col gap-4">
      <div className="flex flex-col gap-3 rounded-2xl border border-border bg-card p-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 id="proto-title" className="text-lg font-extrabold">
              Переключатель прототипа
            </h2>
            <p className="text-sm text-muted-foreground">{info.note}</p>
          </div>
          <div className="flex flex-wrap gap-2">
            <Segmented label="Вариант" value={variant} options={VARIANTS.map((v) => ({ id: v.id, label: v.name }))} onChange={setVariant} />
            <Segmented
              label="Ширина экрана"
              value={width}
              options={WIDTHS.map((w) => ({ id: w, label: `${w} px` }))}
              onChange={setWidth}
            />
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Сценарии">
          {SCENARIOS.map((s) => (
            <button
              key={s.id}
              type="button"
              aria-pressed={scenario === s.id}
              onClick={() => {
                s.run(seance)
                setScenario(s.id)
              }}
              className={cn(
                'min-h-9 rounded-full border px-3 text-sm transition-colors',
                scenario === s.id ? 'border-primary bg-primary/15 text-foreground' : 'border-border text-muted-foreground hover:border-foreground/40 hover:text-foreground',
              )}
            >
              {s.label}
            </button>
          ))}
          <label className="ml-auto inline-flex min-h-9 items-center gap-2 text-sm text-muted-foreground">
            <input
              type="checkbox"
              checked={seance.state.longTitle}
              onChange={(e) => seance.dispatch({ type: 'longTitle', value: e.target.checked })}
              className="size-4 accent-[var(--primary)]"
            />
            Длинный заголовок
          </label>
        </div>
      </div>

      <div ref={stage} className="w-full">
        <div className="mx-auto" style={{ width: width * scale, height: height * scale }}>
          <div
            className={cn(
              'origin-top-left overflow-hidden border border-border bg-background shadow-[0_24px_80px_rgba(0,0,0,0.6)]',
              width < 700 ? 'rounded-[36px]' : 'rounded-2xl',
            )}
            style={{ width, height, transform: `scale(${scale})` }}
            aria-label={`Экран ${width} px`}
          >
            <LayoutContext.Provider value={{ phone: width < 700 }}>
              {variant === 'inline' && <InlineVariant seance={seance} />}
              {variant === 'chat' && <ChatVariant seance={seance} />}
              {variant === 'line' && <LineVariant seance={seance} />}
            </LayoutContext.Provider>
          </div>
        </div>
      </div>
    </section>
  )
}
