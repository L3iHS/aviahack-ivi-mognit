import { useState } from 'react'
import { ConceptA } from './concepts/ConceptA'
import { ConceptB } from './concepts/ConceptB'
import { ConceptC } from './concepts/ConceptC'

const concepts = [
  {
    id: 'a',
    name: 'А · Боковая панель',
    view: ConceptA,
    where: 'Агент живёт в постоянной панели справа (на телефоне — выдвижная шторка). Причина — одна строка под каждым постером, подтверждение открывается по клику.',
    easier: 'Подборка и разговор видны одновременно, переходить между ними не нужно.',
    tradeoff: 'Панель отнимает ширину у витрины, на узких экранах её приходится сворачивать.',
  },
  {
    id: 'b',
    name: 'Б · Афиша',
    view: ConceptB,
    where: 'Лучшее совпадение крупно сверху, остальные — сеткой. Агент — плавающая строка внизу, ответ всплывает над ней. Причина крупно у главного постера и коротко у остальных.',
    easier: 'Сразу понятно, с чего начать, а спросить можно из любого места экрана.',
    tradeoff: 'Строка и ответ закрывают низ экрана, а крупный первый фильм сильнее остальных влияет на выбор.',
  },
  {
    id: 'c',
    name: 'В · Диалог',
    view: ConceptC,
    where: 'Основа — разговор. Подборка — лента постеров внутри ответа агента, причина под каждым, подтверждение раскрывается тут же. Строка ввода закреплена внизу.',
    easier: 'Один линейный поток: запрос, подборка, вопросы, уточнения. Привычно на телефоне.',
    tradeoff: 'Лента показывает мало постеров сразу, а подборка уезжает вверх по мере разговора.',
  },
]

export default function App() {
  const [id, setId] = useState('a')
  const [showNote, setShowNote] = useState(false)
  const current = concepts.find((c) => c.id === id)!
  const View = current.view

  return (
    <div className="flex min-h-dvh flex-col">
      <nav className="sticky top-0 z-30 flex h-20 items-center gap-3 border-b border-line bg-bg/85 px-4 backdrop-blur sm:px-6" aria-label="Концепции">
        <span className="hidden font-display text-lg font-medium sm:block">Сеанс</span>
        <div role="tablist" className="no-scrollbar flex flex-1 gap-1 overflow-x-auto rounded-full bg-raised p-1 sm:flex-none">
          {concepts.map((c) => (
            <button
              key={c.id}
              role="tab"
              aria-selected={c.id === id}
              onClick={() => setId(c.id)}
              className={`shrink-0 rounded-full px-4 py-2 text-sm font-medium transition ${c.id === id ? 'bg-fg text-bg' : 'text-muted hover:text-fg'}`}
            >
              {c.name}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => setShowNote((v) => !v)}
          aria-expanded={showNote}
          className="ml-auto shrink-0 rounded-full border border-line px-4 py-2 text-sm font-medium hover:border-muted"
        >
          О концепции
        </button>
      </nav>
      {showNote && (
        <aside className="animate-fade border-b border-line bg-surface px-4 py-5 sm:px-6">
          <dl className="mx-auto grid max-w-6xl gap-5 text-base md:grid-cols-3">
            <div><dt className="text-sm text-muted">Где чат и причина</dt><dd>{current.where}</dd></div>
            <div><dt className="text-sm text-muted">Что проще</dt><dd>{current.easier}</dd></div>
            <div><dt className="text-sm text-muted">Компромисс</dt><dd>{current.tradeoff}</dd></div>
          </dl>
        </aside>
      )}
      <main key={id} className="flex flex-1 flex-col">
        <View />
      </main>
    </div>
  )
}
