import { useState } from 'react'
import { Backdrop, ReviewPanel, ReviewProvider } from './components/Review'
import { ConceptA } from './concepts/ConceptA'
import { ConceptB } from './concepts/ConceptB'
import { ConceptC } from './concepts/ConceptC'

const concepts = [
  {
    id: 'a',
    name: 'А · Боковая панель',
    view: ConceptA,
    where: 'Короткая реплика агента встроена в выдачу после первого ряда: быстрые ответы и поле «Ответить своими словами». Причина — под каждым постером.',
    noticed: 'Хорошо: реплика стоит прямо среди постеров, но уезжает при прокрутке.',
    space: '4 постера в ряд, реплика занимает один ряд. Постеров видно меньше всего.',
    tradeoff: 'Реплика разрывает сетку, зато отвечать можно, не покидая подборку.',
  },
  {
    id: 'b',
    name: 'Б · Афиша',
    view: ConceptB,
    where: 'Поиск сворачивается в кнопку шапки. «Спросить о подборке» рядом с условиями открывает небольшое поле с контекстом. Причина раскрывается при наведении на постер.',
    noticed: 'Заметно: кнопка рядом с условиями, поле явно называет, о чём вопрос.',
    space: 'Постеры почти всё место: 5 в ряд, поле открывается углом и по закрытию возвращает к тому же месту.',
    tradeoff: 'Причина скрыта до наведения, на телефоне её заменяет короткая строка под постером.',
  },
  {
    id: 'c',
    name: 'В · Диалог',
    view: ConceptC,
    where: 'Основа — разговор. Кнопка «Обсудить» на карточке кладёт фильм в строку ввода как контекст, агент сразу знает тайтл.',
    noticed: 'Очень заметно: строка закреплена внизу, а контекст показан плашкой над ней.',
    space: 'Лента показывает 2–4 постера, подборка уезжает вверх по мере разговора.',
    tradeoff: 'Лучший способ спросить про конкретный фильм, но хуже всего для обзора афиши.',
  },
]

export default function App() {
  const [id, setId] = useState('b')
  const [showNote, setShowNote] = useState(false)
  const [showReview, setShowReview] = useState(false)
  const current = concepts.find((c) => c.id === id)!
  const View = current.view

  return (
    <ReviewProvider>
    <div className="relative isolate flex min-h-dvh flex-col">
      <Backdrop />
      {showReview && <ReviewPanel />}
      <nav className="sticky top-0 z-50 flex h-20 items-center gap-3 border-b border-white/10 bg-bg/70 px-4 backdrop-blur-md sm:px-6" aria-label="Концепции">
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
          onClick={() => setShowReview((v) => !v)}
          aria-expanded={showReview}
          className="ml-auto shrink-0 rounded-full border border-line px-4 py-2 text-sm font-medium hover:border-muted"
        >
          Ревью
        </button>
        <button
          type="button"
          onClick={() => setShowNote((v) => !v)}
          aria-expanded={showNote}
          className="shrink-0 rounded-full border border-line px-4 py-2 text-sm font-medium hover:border-muted"
        >
          О концепции
        </button>
      </nav>
      {showNote && (
        <aside className="animate-fade border-b border-line bg-surface px-4 py-5 sm:px-6">
          <dl className="mx-auto grid max-w-6xl gap-5 text-base md:grid-cols-4">
            <div><dt className="text-sm text-muted">Где чат и причина</dt><dd>{current.where}</dd></div>
            <div><dt className="text-sm text-muted">Заметность уточнения</dt><dd>{current.noticed}</dd></div>
            <div><dt className="text-sm text-muted">Место для постеров</dt><dd>{current.space}</dd></div>
            <div><dt className="text-sm text-muted">Компромисс</dt><dd>{current.tradeoff}</dd></div>
          </dl>
        </aside>
      )}
      <main key={id} className="flex flex-1 flex-col">
        <View />
      </main>
    </div>
    </ReviewProvider>
  )
}
