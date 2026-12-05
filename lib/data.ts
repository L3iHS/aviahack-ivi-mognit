export interface Evidence {
  timecode: string
  quote: string
  before?: string
  after?: string
}

export interface Film {
  id: string
  title: string
  year: number
  genre: string
  hue: number
  reason: string
  badge?: string
  evidence?: Evidence
}

export interface QuestionOption {
  id: string
  label: string
}

export interface Question {
  text: string
  options: QuestionOption[]
}

export type CollectionKind = 'quote' | 'title' | 'mood' | 'check' | 'empty'

export interface Collection {
  id: string
  scope: string
  parentId: string | null
  kind: CollectionKind
  query: string
  headline: string
  summary: string
  films: Film[]
  pool: Film[]
  shown: number
  question?: Question
  answer?: string | null
}

export const LONG_TITLE =
  'Брат: расширенная режиссёрская версия с комментариями автора, неизданными сценами и архивными интервью'

interface Filler {
  title: string
  year: number
  genre: string
  hue: number
  theme: string
  vibe: string
}

const FILLERS: Filler[] = [
  { title: 'Сёстры', year: 2001, genre: 'Боевик, драма', hue: 8, theme: 'родство и выбор между своими и чужими', vibe: 'Напряжённо, но с живым героем' },
  { title: 'Ворошиловский стрелок', year: 1999, genre: 'Драма', hue: 205, theme: 'личная справедливость', vibe: 'Тяжёлая, серьёзная драма' },
  { title: 'Бумер', year: 2003, genre: 'Криминал, драма', hue: 28, theme: 'дружба и дорога без возврата', vibe: 'Динамично, на грани' },
  { title: 'Особенности национальной охоты', year: 1995, genre: 'Комедия', hue: 130, theme: 'мужская компания и неловкие разговоры', vibe: 'Лёгкий смех без напряжения' },
  { title: 'Ирония судьбы', year: 1975, genre: 'Комедия, мелодрама', hue: 255, theme: 'недоразумение, из которого рождается тепло', vibe: 'Уютно и по-домашнему' },
  { title: 'Джентльмены удачи', year: 1971, genre: 'Комедия', hue: 48, theme: 'двойники и спор о том, кто кому свой', vibe: 'Классика, которая всегда работает' },
  { title: 'Движение вверх', year: 2017, genre: 'Драма, спорт', hue: 350, theme: 'командное братство', vibe: 'Эмоционально, с победным финалом' },
  { title: 'Холоп', year: 2019, genre: 'Комедия', hue: 90, theme: 'смена ролей и семейные счёты', vibe: 'Лёгкая комедия на вечер' },
  { title: 'Все умрут, а я останусь', year: 2008, genre: 'Драма', hue: 300, theme: 'отношения с близкими', vibe: 'Тихая и честная история' },
  { title: 'Географ глобус пропил', year: 2013, genre: 'Драма, комедия', hue: 160, theme: 'взрослый, который не стал начальником', vibe: 'Спокойно, чуть грустно и тепло' },
  { title: 'Легенда № 17', year: 2012, genre: 'Спорт, драма', hue: 220, theme: 'товарищи по команде', vibe: 'Воодушевляет' },
  { title: 'Живой', year: 2006, genre: 'Боевик, драма', hue: 0, theme: 'долг перед своими', vibe: 'Напряжённо' },
]

function film(partial: Omit<Film, 'id'> & { id: string }): Film {
  return partial
}

const BRAT: Film = film({
  id: 'brat-1997',
  title: 'Брат',
  year: 1997,
  genre: 'Криминал, драма',
  hue: 350,
  badge: 'Реплика найдена в субтитрах',
  reason:
    'Реплика звучит в сцене спора Данилы с героем, который требует ответа за «своих». Фраза совпадает по смыслу и по тону.',
  evidence: {
    timecode: '00:14:52',
    before: 'Тот, кто стоит рядом, молчит и отводит глаза.',
    quote: '— Не брат ты мне… […]',
    after: 'Окончание реплики скрыто в демонстрационных данных.',
  },
})

const GORKO2: Film = film({
  id: 'gorko-2',
  title: 'Горько! 2',
  year: 2014,
  genre: 'Комедия',
  hue: 40,
  badge: 'Реплика найдена в субтитрах',
  reason:
    'Фраза звучит в комедийной ссоре перед свадьбой — тот же оборот, но с другим смыслом: без угрозы, с обидой.',
  evidence: {
    timecode: '00:02:23',
    before: 'Жених оправдывается за очередную выходку.',
    quote: '— Не брат ты мне, если не приедешь на свадьбу!',
    after: 'Тут же мирятся и идут за стол.',
  },
})

const BRAT2: Film = film({
  id: 'brat-2',
  title: 'Брат 2',
  year: 2000,
  genre: 'Боевик, драма',
  hue: 12,
  badge: 'Похожее по теме',
  reason:
    'Тот же герой и та же тема, но точной фразы в субтитрах нет — показываем как соседний вариант, а не как совпадение.',
})

const BRAT_CHECK: Film = film({
  ...BRAT,
  id: 'brat-1997-check',
  badge: 'Подтверждает цитату из подборки',
  reason:
    'Проверил именно этот фильм: реплика из вашей исходной подборки действительно звучит здесь, тот же таймкод.',
})

const BRAT_TITLE: Film = film({
  ...BRAT,
  id: 'brat-1997-title',
  badge: 'Совпадение по названию',
  reason: 'Название совпадает с вашим запросом дословно. Самый известный фильм с таким названием в каталоге.',
  evidence: undefined,
})

const BRATSTVO: Film = film({
  id: 'bratstvo',
  title: 'Властелин колец: Братство Кольца',
  year: 2001,
  genre: 'Фэнтези, приключения',
  hue: 140,
  badge: 'Слово в названии',
  reason: 'В названии есть слово «Братство» — совпадение частичное, по смыслу далеко от «Брата».',
})

const AMELIE: Film = film({
  id: 'amelie',
  title: 'Амели',
  year: 2001,
  genre: 'Комедия, мелодрама',
  hue: 150,
  badge: 'Выдохнуть',
  reason: 'Тихая и светлая история: после трудной сессии не нужно ничего решать, можно просто смотреть.',
})

const VEGAS: Film = film({
  id: 'vegas',
  title: 'Мальчишник в Вегасе',
  year: 2009,
  genre: 'Комедия',
  hue: 38,
  badge: 'Отпраздновать',
  reason: 'Громкая комедия, если хочется отметить конец экзаменов с друзьями.',
})

const LUBOV: Film = film({
  id: 'lubov-golubi',
  title: 'Любовь и голуби',
  year: 1984,
  genre: 'Комедия, мелодрама',
  hue: 20,
  badge: 'Тепло и по-домашнему',
  reason: 'Тёплая семейная история о возвращении домой — созвучна вашему «наконец добрался».',
})

const GRAND: Film = film({
  id: 'grand-budapest',
  title: 'Отель «Гранд Будапешт»',
  year: 2014,
  genre: 'Комедия, приключения',
  hue: 330,
  badge: 'Выдохнуть',
  reason: 'Нарядная и неторопливая комедия: красиво, аккуратно и без тяжёлых сюжетных поворотов.',
})

const PARTY_GORKO: Film = film({
  id: 'gorko-1',
  title: 'Горько!',
  year: 2013,
  genre: 'Комедия',
  hue: 45,
  badge: 'Отпраздновать',
  reason: 'Свадебный хаос и шумные гости — под настроение «отметить с размахом».',
})

const PARTY_KOROL: Film = film({
  id: 'party-king',
  title: 'Однажды в Вегасе',
  year: 2008,
  genre: 'Комедия, мелодрама',
  hue: 280,
  badge: 'Отпраздновать',
  reason: 'Весёлая и яркая комедия с лёгким сюжетом — повод порадоваться вместе.',
})

function fillPool(kind: CollectionKind, id: string, offset = 0): Film[] {
  return FILLERS.map((f, i) => {
    const n = (i + offset) % FILLERS.length
    const x = FILLERS[n]
    const reason =
      kind === 'quote'
        ? `Тема близка к вашей реплике: ${x.theme}. Подтверждения в субтитрах нет.`
        : kind === 'title'
          ? `Рядом по жанру и теме: ${x.genre.toLowerCase()}. Название с запросом не совпадает.`
          : `${x.vibe}. Подходит под ваше настроение.`
    return {
      id: `${id}-${n}-${i}`,
      title: x.title,
      year: x.year,
      genre: x.genre,
      hue: x.hue,
      reason,
      badge: kind === 'mood' ? undefined : 'Похожее по теме',
    }
  })
}

export function normalize(text: string): string {
  return text
    .toLowerCase()
    .replace(/ё/g, 'е')
    .replace(/[«»"“”„.,!?…:;()\-–—]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

export type SearchBuilder = (id: string, query: string, longTitle: boolean) => Omit<Collection, 'scope' | 'parentId'>

export function buildSearch(id: string, query: string, longTitle: boolean): Omit<Collection, 'scope' | 'parentId'> {
  const n = normalize(query)
  const withLong = (films: Film[]) => films
  void longTitle

  if (n.includes('не брат ты мне')) {
    return {
      id,
      kind: 'quote',
      query,
      headline: 'Нашёл 2 фильма с такой репликой',
      summary: 'Совпадения подтверждены субтитрами. Третья карточка — соседний вариант без точной цитаты.',
      films: withLong([BRAT, GORKO2, BRAT2]),
      pool: fillPool('quote', id),
      shown: 0,
    }
  }
  if (n === 'брат') {
    return {
      id,
      kind: 'title',
      query,
      headline: 'Совпадение по названию',
      summary: 'Самое точное совпадение — первым. Дальше — продолжение и частичные совпадения.',
      films: withLong([BRAT_TITLE, BRAT2, BRATSTVO]),
      pool: fillPool('title', id, 3),
      shown: 0,
    }
  }
  if (n.includes('сдал') && n.includes('экзамен')) {
    return {
      id,
      kind: 'mood',
      query,
      headline: 'Подборка на вечер после экзамена',
      summary: 'Три разных настроения: тихое, праздничное и тёплое. Выбор уточнять не обязательно.',
      films: withLong([AMELIE, VEGAS, LUBOV]),
      pool: fillPool('mood', id, 5),
      shown: 0,
      question: {
        text: 'Хочется выдохнуть или отпраздновать?',
        options: [
          { id: 'calm', label: 'Хочу выдохнуть' },
          { id: 'party', label: 'Хочу отпраздновать' },
        ],
      },
      answer: null,
    }
  }
  return {
    id,
    kind: 'empty',
    query,
    headline: 'Ничего подходящего не нашлось',
    summary: '',
    films: [],
    pool: [],
    shown: 0,
  }
}

export function buildCheck(id: string, query: string): Omit<Collection, 'scope' | 'parentId'> {
  return {
    id,
    kind: 'check',
    query,
    headline: 'Проверка в «Брате»',
    summary: 'Агент проверил только один фильм из исходной подборки.',
    films: [BRAT_CHECK],
    pool: [],
    shown: 0,
  }
}

export function applyMoodAnswer(c: Collection, option: 'calm' | 'party'): Collection {
  const films =
    option === 'calm'
      ? [AMELIE, LUBOV, GRAND]
      : [VEGAS, PARTY_GORKO, PARTY_KOROL]
  const pool = fillPool('mood', c.id, option === 'calm' ? 9 : 2)
  return {
    ...c,
    films,
    pool,
    shown: 0,
    answer: option,
    summary:
      option === 'calm'
        ? 'Уточнено: хочется выдохнуть. Спокойные фильмы теперь идут первыми.'
        : 'Уточнено: хочется отпраздновать. Весёлые фильмы теперь идут первыми.',
    headline: option === 'calm' ? 'Подборка для спокойного вечера' : 'Подборка для праздника',
  }
}

export const SUGGESTIONS: Record<CollectionKind, string[]> = {
  quote: ['Проверь в «Брате»'],
  mood: ['Хочу выдохнуть', 'Хочу отпраздновать'],
  title: [],
  check: [],
  empty: [],
}

export const EXAMPLES = ['не брат ты мне', 'Брат', 'Сдал последний экзамен, наконец добрался домой']
