// Демонстрационные данные для прототипа. В рабочий код не переносятся:
// названия, рейтинги, реплика и время в дорожке придуманы для макета.

export const POSTERS = [
  { uid: 'c:15421', title: 'Царевна и дракон. Магическая книга', poster_url: 'https://thumbs.dfs.ivi.ru/storage0/contents/d/b/2a8248888f4c8096f24a02c7cb4a49.jpg' },
  { uid: 'm:667710', title: 'Пробрались в школу в 3 часа ночи. Денис Кукояка', poster_url: 'https://thumbs.dfs.ivi.ru/storage0/contents/e/5/3675ad498845d8a75050e6e53c2b93.jpeg' },
  { uid: 'c:22188', title: 'Бездна', poster_url: 'https://thumbs.dfs.ivi.ru/storage0/contents/2/1/1de11363fc4977ac899bb7989d98ad.jpeg' },
  { uid: 'm:58914', title: 'Обитаемый остров', poster_url: 'https://thumbs.dfs.ivi.ru/storage0/contents/4/9/96b66b8d5242c79811014f887da875.jpg' },
  { uid: 'm:472989', title: 'Эйфель', poster_url: 'https://thumbs.dfs.ivi.ru/storage0/contents/2/5/ad5a9d80734d5b82f13e39f08f9b8d.jpg' },
  { uid: 'c:18018', title: 'За день до...', poster_url: 'https://thumbs.dfs.ivi.ru/storage0/contents/d/c/8c006ed5654d8f9fc35c4f40c50daf.jpg' },
  { uid: 'c:21647', title: 'Кеша изобретает. Ми-ми-мишки', poster_url: 'https://thumbs.dfs.ivi.ru/storage0/contents/4/3/e37d474d8f4f7c99608d72b174cbab.jpg' },
  { uid: 'm:652839', title: 'Запретный город', poster_url: 'https://thumbs.dfs.ivi.ru/storage0/contents/f/d/8c9dba62774c7fb544b5e59a99375a.jpeg' },
  { uid: 'm:643891', title: 'Привет, медведь!', poster_url: 'https://thumbs.dfs.ivi.ru/storage0/contents/4/5/5ca7b12e7a447fb9842deec123c4d2.jpg' },
  { uid: 'c:19675', title: 'Ключ от чужой жизни', poster_url: 'https://thumbs.dfs.ivi.ru/storage0/contents/8/9/5fc88bc63f4359b9158d2645ade3b4.jpg' },
  { uid: 'c:10000', title: 'Октонавты', poster_url: 'https://thumbs.dfs.ivi.ru/storage0/contents/2/3/a0a9f0c5f7404989f5980967ab4b0e.jpg' },
  { uid: 'c:14407', title: 'Любовь к подделке', poster_url: 'https://thumbs.dfs.ivi.ru/storage0/contents/7/5/a8f3c703e542aa9d2c81df4957eab5.jpg' },
];

export const EXAMPLES = [
  'Фильм с Хабенским до полутора часов, хочется чего-то лёгкого, лучше российское',
  'Корейская дорама про врачей',
  'Брат',
  'Брат 2',
];

export const QUERIES = {
  light: EXAMPLES[0],
  doctors: EXAMPLES[1],
  empty: 'Фильм про колонизацию Марса зимой',
  refine: 'только до полутора часов',
};

const IVI = 'https://www.ivi.ru/';
const wall = name => `/wall/${name}.jpg`;
const lightCast = ['Константин Хабенский'];

const base = (uid, title, kind, year, country, age, rating, minutes, poster, extra) =>
  ({ uid, title, kind, year_from: year, country, age, rating, minutes, poster: wall(poster), url: IVI, ...extra });

const POOL = [
  base('demo:mayak', 'Маяк', 'movie', 2021, 'Россия', 12, 7.4, 86, 'mayak', {
    cast: lightCast, tags: ['лёгк', 'комеди', 'добр', 'море'],
    reason: 'Хабенский играет смотрителя маяка, фильм идёт 86 минут и держится на мягком юморе.',
    synopsis: 'Смотритель маяка принимает у себя незваных гостей и постепенно выясняет, что тихая жизнь у моря устроена сложнее, чем казалось.',
    details: { original: 'Маяк', director: 'Демо-режиссёр', genres: 'Комедия, драма' },
  }),
  base('demo:abonement', 'Последний абонемент', 'movie', 2018, 'Россия', 12, 7.1, 84, 'posledniy-abonement', {
    cast: lightCast, tags: ['лёгк', 'комеди', 'музык'],
    reason: 'Лёгкая комедия с Хабенским на 84 минуты.',
    synopsis: 'Хозяин районного бассейна обещает постоянным посетителям последний сезон и вдруг находит повод его отложить.',
    details: { original: 'Последний абонемент', director: 'Демо-режиссёр', genres: 'Комедия' },
  }),
  base('demo:office', 'Офис 404', 'movie', 2020, 'Россия', 16, 6.8, 89, 'ofis-404', {
    cast: lightCast, tags: ['лёгк', 'комеди', 'офис'],
    reason: 'Офисная комедия с Хабенским, меньше полутора часов.',
    synopsis: 'Один день в офисе, где пропал сервер, а вместе с ним и привычный порядок.',
    details: { original: 'Офис 404', director: 'Демо-режиссёр', genres: 'Комедия' },
  }),
  base('demo:tea', 'Чай в четыре', 'movie', 2016, 'Россия', 6, 7.0, 79, 'chai-v-chetyre', {
    cast: lightCast, tags: ['лёгк', 'добр', 'семь'],
    reason: 'Добрая короткая история с Хабенским, 79 минут.',
    synopsis: 'Соседи раз в неделю собираются на чай, и каждый раз кто-нибудь приносит неожиданную новость.',
    details: { original: 'Чай в четыре', director: 'Демо-режиссёр', genres: 'Драма, комедия' },
  }),
  base('demo:crossword', 'Кроссворд', 'movie', 2017, 'Россия', 12, 7.2, 112, 'krossvord', {
    cast: lightCast, tags: ['загад', 'детектив'],
    reason: 'Хабенский в загадочной истории, но фильм идёт почти два часа.',
    synopsis: 'Разгадывая газетный кроссворд, героиня замечает, что ответы повторяют события её двора.',
    details: { original: 'Кроссворд', director: 'Демо-режиссёр', genres: 'Детектив' },
  }),
  base('demo:ladoga', 'Небо над Ладогой', 'movie', 2019, 'Россия', 16, 7.8, 128, 'nebo-nad-ladogoy', {
    cast: lightCast, tags: ['драм', 'война', 'истор'],
    reason: 'Историческая драма с Хабенским, длинный фильм без лёгкого тона.',
    synopsis: 'Лётчик возвращается на озеро, где прошла его молодость, и пересматривает прошлое.',
    details: { original: 'Небо над Ладогой', director: 'Демо-режиссёр', genres: 'Драма, история' },
  }),
  base('demo:doctor', 'Тюремный врач', 'series', 2020, 'Южная Корея', 16, 8.1, null, 'ozero', {
    year_to: 2020, cast: ['Демо-актёр'], tags: ['корейск', 'дорам', 'врач', 'хирург', 'тюрьм', 'больниц'],
    reason: 'Главный герой — хирург, который работает в тюрьме.',
    synopsis: 'Талантливого хирурга переводят в тюремный лазарет. Здесь нет привычной техники и любой пациент может оказаться опасным, но именно здесь ему приходится вспомнить, зачем он выбрал профессию.',
    details: { original: 'Демо-название', director: 'Демо-режиссёр', genres: 'Драма, медицина' },
    quote: { text: 'Здесь, за решёткой, мне тоже нужны руки хирурга.', source: 'Субтитры', release: 'WEB-DL 1080p', start_ms: 1458000, time_label: 'в дорожке', match_kind: 'literal' },
  }),
  base('demo:night-shift', 'Ночная смена', 'series', 2022, 'Южная Корея', 16, 7.6, null, 'nochnoy-ekspress', {
    cast: ['Демо-актёр'], tags: ['корейск', 'дорам', 'врач', 'больниц', 'ночь'],
    reason: 'Корейская дорама о врачах ночного отделения.',
    synopsis: 'Команда врачей ночной смены принимает пациентов, которых днём не пускают в приёмный покой.',
    details: { original: 'Демо-название', director: 'Демо-режиссёр', genres: 'Драма, медицина' },
  }),
  base('demo:white-coat', 'Белый халат', 'series', 2019, 'Южная Корея', 12, 7.3, null, 'shato', {
    cast: ['Демо-актёр'], tags: ['корейск', 'дорам', 'врач', 'больниц', 'интерн'],
    reason: 'Дорама про интернов в университетской больнице.',
    synopsis: 'Первый год интернов в большой больнице: дежурства, ошибки и неожиданная дружба.',
    details: { original: 'Демо-название', director: 'Демо-режиссёр', genres: 'Драма, медицина' },
  }),
  base('demo:neighbors', 'Соседи', 'movie', 2015, 'Россия', 12, 6.9, 96, 'sosedi', {
    cast: ['Демо-актёр'], tags: ['брат', 'комеди', 'лёгк', 'семь'],
    reason: 'Два брата делят одну квартиру, а потом и одну историю.',
    synopsis: 'Братья, которые не разговаривали много лет, вынуждены вместе жить в родительской квартире.',
    details: { original: 'Соседи', director: 'Демо-режиссёр', genres: 'Комедия' },
  }),
  base('demo:wing', 'Крыло', 'movie', 2012, 'Россия', 16, 7.0, 104, 'krylo', {
    cast: ['Демо-актёр'], tags: ['брат', 'драм', 'авиац'],
    reason: 'Старший брат ищет младшего на заброшенном аэродроме.',
    synopsis: 'Поиски пропавшего брата приводят героя на аэродром, который давно не принимает рейсов.',
    details: { original: 'Крыло', director: 'Демо-режиссёр', genres: 'Драма' },
  }),
  base('demo:signal', 'Сигнал', 'series', 2021, 'Россия', 16, 7.5, null, 'signal', {
    cast: ['Демо-актёр'], tags: ['брат', 'триллер', 'связь'],
    reason: 'Сериал о братьях, которые принимают странный сигнал.',
    synopsis: 'Братья-радиолюбители ловят передачу, которой не должно быть в эфире.',
    details: { original: 'Сигнал', director: 'Демо-режиссёр', genres: 'Триллер' },
  }),
];

const stopwords = new Set(['про', 'для', 'что', 'как', 'или', 'при', 'над', 'под', 'это', 'хочу', 'нужно', 'можно']);
const stem = w => (w.length > 5 ? w.slice(0, 5) : w.length > 3 ? w.slice(0, 4) : w);

function parse(text, refine) {
  let rest = text.toLowerCase();
  const take = regex => {
    const m = rest.match(regex);
    if (m) rest = rest.replace(m[0], ' ');
    return m;
  };
  const c = { wishes: [] };
  const hours = take(/до (\d+) час/);
  const minutes = take(/до (\d+) мин/);
  if (take(/до полутора часов|часа полтора|полтора часа/)) c.maxMinutes = 90;
  if (minutes) c.maxMinutes = Number(minutes[1]);
  else if (hours) c.maxMinutes = Number(hours[1]) * 60;
  const actor = text.match(/(?:^|\s)с ([А-ЯЁ][а-яё]+(?:ом|ым|им|ой|ей))(?![а-яё])/);
  if (actor) { c.actor = actor[1].slice(0, 5).toLowerCase(); c.actorLabel = 'с ' + actor[1]; rest = rest.replace(actor[0].toLowerCase(), ' '); }
  const wish = take(/хочется [^,.;]+/);
  if (wish) c.wishes.push(wish[0].trim());
  const better = take(/лучше [^,.;]+/);
  if (better) c.wishes.push(better[0].trim());
  if (take(/корейск\S*/)) c.country = 'Южная Корея';
  if (take(/дорам\S*/)) c.kind = 'series';
  else if (take(/сериал\S*/)) c.kind = 'series';
  else if (take(/фильм\S*/)) c.kind = 'movie';
  const topic = take(/про [а-яё]+(?: [а-яё]+)?/);
  if (topic) c.topic = topic[0];
  if (!refine) {
    const source = (topic ? topic[0].slice(4) : '') + ' ' + rest;
    c.tokens = source.split(/[^а-яёa-z0-9]+/).filter(w => w.length > 2 && !/^\d+$/.test(w) && !stopwords.has(w)).map(stem);
  }
  return c;
}

function merge(old, add) {
  const next = { ...old, ...Object.fromEntries(Object.entries(add).filter(([k, v]) => k !== 'wishes' && k !== 'tokens' && v != null)) };
  next.wishes = [...(old.wishes || []), ...(add.wishes || [])];
  next.tokens = add.tokens || old.tokens || [];
  return next;
}

function interpret(c) {
  const strict = [];
  if (c.kind === 'series' && c.country === 'Южная Корея') strict.push('корейская дорама');
  else {
    if (c.kind) strict.push(c.kind === 'series' ? 'сериал' : 'фильм');
    if (c.country) strict.push('из Кореи');
  }
  if (c.actorLabel) strict.push(c.actorLabel);
  if (c.maxMinutes) strict.push('до ' + c.maxMinutes + ' минут');
  if (c.topic) strict.push(c.topic);
  return { strict, preferences: c.wishes || [] };
}

function rank(c) {
  const wishText = (c.wishes || []).join(' ');
  return POOL.filter(card => {
    if (c.kind && card.kind !== c.kind) return false;
    if (c.country && card.country !== c.country) return false;
    if (c.maxMinutes && card.minutes && card.minutes > c.maxMinutes) return false;
    if (c.actor && !card.cast.some(n => n.toLowerCase().includes(c.actor))) return false;
    return true;
  }).map(card => {
    const hay = [card.title, ...card.tags, card.synopsis].join(' ').toLowerCase();
    const matched = (c.tokens || []).filter(t => hay.includes(t)).length;
    let score = matched;
    if (/лёгк/.test(wishText) && card.tags.includes('лёгк')) score += 0.5;
    if (/росси/.test(wishText) && card.country === 'Россия') score += 0.25;
    return { card, matched, score };
  }).filter(r => !(c.tokens || []).length || r.matched > 0)
    .sort((a, b) => b.score - a.score || (a.card.minutes || 999) - (b.card.minutes || 999))
    .map(r => r.card);
}

function toHit(card) {
  const { cast, tags, reason, quote, details, ...item } = card;
  const reasons = [{ kind: 'summary', text: reason, url: card.url }];
  if (quote) reasons.push({ kind: 'scene', ...quote });
  return { item: { ...item, cast, details }, reasons };
}

export function demoSearch(request) {
  const ctx = request.context || {};
  const add = parse(request.query, Boolean(ctx.refine));
  const constraints = request.cursor ? ctx.constraints : ctx.refine ? merge(ctx.constraints || {}, add) : add;
  const unchanged = ctx.refine && !add.maxMinutes && !add.wishes.length && !add.kind && !add.actor;
  const all = rank(constraints);
  const offset = Number(request.cursor || 0);
  const size = request.k || 3;
  const hits = all.slice(offset, offset + size).map(toHit);
  const response = {
    status: all.length ? 'ok' : 'no_results',
    hits,
    next_cursor: offset + size < all.length ? String(offset + size) : null,
    interpretation: interpret(constraints),
    context: { constraints, refine: false, turns: [...(ctx.turns || []), request.query] },
    total: all.length,
  };
  if (!all.length) response.message = 'В каталоге нет подходящего. Уберите самое строгое условие или опишите иначе.';
  if (unchanged) { response.selection_unchanged = true; response.message = 'Подборка осталась прежней: это условие мне не удалось применить. Попробуйте назвать длительность, жанр или актёра.'; }
  else if (ctx.refine) response.message = all.length ? `Оставила ${all.length === 1 ? 'один вариант' : 'варианты, которые подходят'}: ${hits.map(h => '«' + h.item.title + '»').join(', ')}.` : 'После уточнения ничего не осталось.';
  return new Promise(resolve => setTimeout(() => resolve(response), request.cursor ? 600 : 380));
}

export function cardAnswer(item, question) {
  const q = question.toLowerCase();
  if (/сколько|длит|минут/.test(q)) return item.minutes ? `«${item.title}» идёт ${item.minutes} минут.` : `«${item.title}» — сериал, длительность серий в карточке не указана.`;
  if (/отлич/.test(q)) return `Главное: ${item.title} — ${item.kind === 'series' ? 'сериал' : 'фильм'}, ${item.country}, ${item.age}+.`;
  return `О «${item.title}»: ${item.synopsis}`;
}

export function seedHistory() {
  const mk = async (id, query, extra = {}) => {
    const response = await demoSearch({ query, k: 3 });
    return { id, conversation: id, query, inputContext: null, response: { ...response }, discussion: [{ query, answer: '' }], ...extra };
  };
  return Promise.all([
    mk('h1', QUERIES.light),
    mk('h2', 'Брат'),
    mk('h3', 'Хочется посмотреть что-нибудь спокойное на вечер, чтобы без громких сцен, желательно российское, не длиннее полутора часов, с хорошей музыкой и лёгким юмором, но не пародию'),
  ]);
}
