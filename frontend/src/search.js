const historyKey = 'seans.search.v1';

export function safeUrl(value, iviOnly = false) {
  try {
    const url = new URL(value);
    if (!['https:', 'http:'].includes(url.protocol) || url.username || url.password) return null;
    if (iviOnly && !/(^|\.)ivi\.ru$/i.test(url.hostname)) return null;
    return url.href;
  } catch {
    return null;
  }
}

export function readHistory() {
  try {
    const entries = JSON.parse(localStorage.getItem(historyKey));
    return Array.isArray(entries) ? entries.filter(e => typeof e?.query === 'string' && Array.isArray(e.response?.hits)) : [];
  } catch {
    return [];
  }
}

export function writeHistory(entries) {
  try {
    localStorage.setItem(historyKey, JSON.stringify(entries));
  } catch {
    // When storage is full or disabled the current session still keeps its snapshots.
  }
}

export async function fetchSearch(request, signal) {
  const result = await fetch('/api/search', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request), signal,
  });
  if (result.status === 409) {
    const failure = await result.json();
    if (['cursor_unavailable', 'snapshot_mismatch'].includes(failure.code)) throw new Error(failure.code);
  }
  if (!result.ok) throw new Error('search');
  const data = await result.json();
  if (!Array.isArray(data.hits) || data.status === 'error') throw new Error('search');
  return data;
}

export function conditions(response) {
  if (response?.interpretation) return response.interpretation;
  const c = response?.plan?.constraints || {};
  const kinds = { movie: 'Фильм', series: 'Сериал' };
  const strict = [
    ...(c.kinds || []).map(k => kinds[k] || k), ...(c.genres_all || []),
    ...(c.genres_any || []), ...(c.tags_all || []), ...(c.countries_any || []),
    ...(c.categories_any || []), ...[...(c.genres_not || []), ...(c.tags_not || []), ...(c.countries_not || [])].map(x => 'Без: ' + x),
  ];
  if (c.year_min != null) strict.push('С ' + c.year_min + ' года');
  if (c.year_max != null) strict.push('По ' + c.year_max + ' год');
  if (c.age_max != null) strict.push('До ' + c.age_max + '+');
  if (c.rating_min != null) strict.push((c.rating_min_exclusive ? 'Рейтинг выше ' : 'Рейтинг от ') + c.rating_min);
  if (c.rating_max != null) strict.push((c.rating_max_exclusive ? 'Рейтинг ниже ' : 'Рейтинг до ') + c.rating_max);
  return { strict, preferences: response?.plan?.semantic_text ? [response.plan.semantic_text] : [] };
}
