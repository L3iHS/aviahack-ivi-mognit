const rows = [
  {
    label: 'Действий до нового поиска из диалога с агентом',
    a: '1 — ввод в верхнем поле, Enter',
    b: '1 — поле поиска всегда над чатом',
    c: '1, а если выбран «Ответить агенту», то 2 — сначала переключатель',
  },
  {
    label: 'Действий до уточнения подборки',
    a: '1 — поле агента внутри подборки',
    b: '2 на телефоне (открыть панель), 1 на десктопе',
    c: '2 — переключатель, затем ввод (после ответа режим сбрасывается)',
  },
  {
    label: 'Видно ли адресата до отправки',
    a: 'Да: два поля с подписями «Новый поиск» и «Агент — про эту подборку»',
    b: 'Да: поиск и чат — разные поверхности, в чате заголовок с подборкой',
    c: 'Да, но только по строке-подсказке и цвету кнопки: поле одно',
  },
  {
    label: 'Место для карточек на телефоне 390 px',
    a: 'Хуже всех при первом экране: поле агента между шапкой и карточками (~150 px)',
    b: 'Лучше всех: панель закрыта — карточки на весь экран, ~58% при открытой',
    c: 'Постоянная панель ~150 px внизу, зато шапка короче',
  },
]

export function Comparison() {
  return (
    <section aria-labelledby="cmp-title" className="rounded-2xl border border-border bg-card p-4 sm:p-5">
      <h2 id="cmp-title" className="text-lg font-extrabold">
        Сравнение вариантов
      </h2>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[760px] border-collapse text-left text-sm">
          <caption className="sr-only">Сравнение трёх вариантов размещения действий</caption>
          <thead>
            <tr className="border-b border-border text-xs text-muted-foreground">
              <th scope="col" className="py-2 pr-3 font-semibold" />
              <th scope="col" className="px-3 py-2 font-semibold">А · Среди карточек</th>
              <th scope="col" className="px-3 py-2 font-semibold">Б · Компактный чат</th>
              <th scope="col" className="px-3 py-2 font-semibold">В · Одна строка</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.label} className="border-b border-border align-top last:border-0">
                <th scope="row" className="py-3 pr-3 font-semibold text-foreground">{r.label}</th>
                <td className="px-3 py-3 text-muted-foreground">{r.a}</td>
                <td className="px-3 py-3 text-muted-foreground">{r.b}</td>
                <td className="px-3 py-3 text-muted-foreground">{r.c}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-4 rounded-xl border border-primary/40 bg-primary/10 p-4">
        <p className="text-xs font-semibold text-accent-text">Рекомендация</p>
        <p className="mt-1 text-base font-bold text-balance">Вариант Б — компактный чат отдельно от поиска.</p>
        <p className="mt-1 text-sm leading-relaxed text-muted-foreground text-pretty">
          Поиск остаётся одним вводом и никогда не меняет смысл, а диалог с агентом закрыт в отдельной поверхности, где контекст — всегда в заголовке.
          Главный компромисс: чтобы ответить агенту на телефоне, нужен лишний тап, а вопрос агента менее заметен, чем в варианте А, — его приходится
          выносить подсказкой над карточками.
        </p>
      </div>
    </section>
  )
}
