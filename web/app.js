"use strict";
/* Демо-интерфейс агента подбора. Чистый JS, без зависимостей.
   Правило безопасности: любой динамический текст в HTML-шаблонах проходит через esc();
   готовые HTML-фрагменты хранятся в переменных/функциях с суффиксом Html. */

const $ = (id) => document.getElementById(id);
const HIST_KEY = "ivi_agent_history_v1";
const MAX_CMP = 3;

function esc(v) {
  return String(v == null ? "" : v).replace(/[&<>"'`]/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;", "`": "&#96;" }[c]));
}
/* ссылки допускаем только http(s) */
function safeUrl(u) { return /^https?:\/\//i.test(String(u || "")) ? String(u) : ""; }

const STATE = { data: null, picked: new Map(), lastQuery: "" };

/* ------------------------------------------------------------ форматирование */
function yearsText(it) {
  if (!it.year_from) return "год не указан";
  if (it.kind === "movie" || it.year_to === it.year_from) return String(it.year_from);
  return it.year_to ? `${it.year_from}–${it.year_to}` : `с ${it.year_from}`;
}
function kindText(k) { return k === "series" ? "Сериал" : "Фильм"; }
function ratingText(r) { return r == null ? "—" : Number(r).toFixed(1); }
function ageText(a) { return a == null ? "—" : `${a}+`; }
function fmtMs(v) { return v >= 100 ? `${Math.round(v)} мс` : `${Number(v).toFixed(1)} мс`; }

const FIELD_LABELS = {
  kinds: ["Тип", false], genres_all: ["Жанр", false], genres_any: ["Жанр (любой из)", false],
  genres_not: ["Без жанра", true], tags_all: ["Метка", false], tags_not: ["Без метки", true],
  countries_any: ["Страна", false], countries_not: ["Не страна", true], categories_any: ["Категория", false],
};
const KIND_RU = { movie: "фильм", series: "сериал" };
const STRATEGY_RU = {
  filter: "Фильтры по каталогу", semantic: "Поиск по смыслу и сюжету", hybrid: "Гибрид: фильтры + смысл",
};
const STRATEGY_WHY = {
  filter: "Запрос целиком выражается полями каталога, дорогой смысловой поиск не нужен.",
  semantic: "В запросе нет фильтров каталога, нужно искать по сюжету и смыслу.",
  hybrid: "Фильтры сужают кандидатов, затем сюжетное условие проверяется смысловым поиском.",
};
const STAGE_RU = {
  parse: "разбор запроса", plan: "план", filter: "фильтры", filters: "фильтры", semantic: "смысловой поиск",
  rank: "ранжирование", ranking: "ранжирование", explain: "объяснения", enrich: "обогащение", total: "всего",
  substring: "подстрока",
};
const REASON_ICON = { filter: "▦", text: "¶", theme: "◈", rating: "★", caveat: "!" };
const REASON_KIND_RU = { filter: "фильтр", text: "текст", theme: "тема", rating: "рейтинг", caveat: "оговорка" };

/* ------------------------------------------------------------ подсветка */
function termRegex(terms) {
  const list = (terms || []).map((t) => String(t).trim()).filter((t) => t.length >= 2)
    .sort((a, b) => b.length - a.length)
    .map((t) => t.replace(/[.*+?^\${}()|[\]\\]/g, "\\$&"));
  if (!list.length) return null;
  return new RegExp(`(${list.join("|")})[\\p{L}\\p{N}]*`, "giu");
}
/* Возвращает безопасный HTML: каждый кусок исходного текста проходит esc(). */
function highlightHtml(text, terms) {
  const src = String(text == null ? "" : text);
  const re = termRegex(terms);
  if (!re) return esc(src);
  let out = "", last = 0, m;
  while ((m = re.exec(src)) !== null) {
    if (m[0].length === 0) { re.lastIndex++; continue; }
    out += esc(src.slice(last, m.index)) + "<mark>" + esc(m[0]) + "</mark>";
    last = m.index + m[0].length;
  }
  return out + esc(src.slice(last));
}

/* ------------------------------------------------------------ постер */
function hue(s) { let h = 0; for (const c of String(s)) h = (h * 31 + c.codePointAt(0)) % 360; return h; }
function initials(t) {
  const w = String(t).replace(/[^\p{L}\p{N}\s]/gu, "").split(/\s+/).filter(Boolean);
  return ((w[0] || "?")[0] + (w[1] ? w[1][0] : "")).toUpperCase();
}
function posterHtml(it, rank) {
  const h = hue(it.title);
  const style = `background:linear-gradient(160deg,hsl(${h} 55% 32%),hsl(${(h + 50) % 360} 60% 16%))`;
  const src = safeUrl(it.poster);
  const imgHtml = src
    ? `<img src="${esc(src)}" alt="Постер: ${esc(it.title)}" loading="lazy" referrerpolicy="no-referrer">` : "";
  return `<div class="poster">
    <span class="rank" aria-label="Место ${esc(rank)}">#${esc(rank)}</span>
    <div class="ph" style="${esc(style)}" aria-hidden="true"><span class="ini">${esc(initials(it.title))}</span><span class="pt">${esc(it.title)}</span></div>
    ${imgHtml}</div>`;
}
/* ошибка загрузки постера: убираем img, остаётся плейсхолдер (error не всплывает -> capture) */
document.addEventListener("error", (e) => {
  const t = e.target;
  if (t && t.tagName === "IMG" && t.closest(".poster")) t.remove();
}, true);

/* ------------------------------------------------------------ причины */
function isEnrich(r) { return String(r.source || "").startsWith("enrich:"); }
function sourceHtml(r) {
  const enr = isEnrich(r);
  const badgeHtml = enr
    ? `<span class="badge badge-enr" title="Данные, добавленные поверх каталога">обогащение</span>`
    : `<span class="badge badge-cat" title="Поле каталога Иви">каталог</span>`;
  const u = safeUrl(r.url);
  const linkHtml = u ? `<a href="${esc(u)}" target="_blank" rel="noopener noreferrer">источник ↗</a>` : "";
  return `<span class="src">${badgeHtml}<code>${esc(r.source)}</code>${linkHtml}</span>`;
}
function reasonHtml(r, terms) {
  const kind = REASON_ICON[r.kind] ? r.kind : "text";
  const cls = (isEnrich(r) ? "enr " : "") + (kind === "caveat" ? "cav" : "");
  return `<li class="${esc(cls.trim())}"><span class="ico k-${esc(kind)}" title="${esc(REASON_KIND_RU[kind])}" aria-label="${esc(REASON_KIND_RU[kind])}">${esc(REASON_ICON[kind])}</span>
    <div><div>${highlightHtml(r.text, terms)}</div>${sourceHtml(r)}</div></li>`;
}

/* ------------------------------------------------------------ карточка */
function cardHtml(h) {
  const it = h.item;
  const terms = h.matched_terms || [];
  const picked = STATE.picked.has(it.uid);
  const genresHtml = (it.genres || []).map((g) => `<span class="badge badge-kind">${esc(g)}</span>`).join(" ");
  const reasonsHtml = (h.reasons || []).map((r) => reasonHtml(r, terms)).join("");
  const partsEntries = Object.entries(h.score_parts || {});
  const partsHtml = partsEntries.length
    ? `<details class="parts"><summary>Из чего сложен балл ${esc(Number(h.score).toFixed(3))}</summary>${partsEntries
      .map(([k, v]) => `<div>${esc(k)}: ${esc(Number(v).toFixed(3))}</div>`).join("")}</details>`
    : "";
  const linkU = safeUrl(it.url);
  const openHtml = linkU
    ? `<a class="open-link" href="${esc(linkU)}" target="_blank" rel="noopener noreferrer" aria-label="Открыть на Иви: ${esc(it.title)}">Открыть на Иви ↗</a>` : "";
  const matchedHtml = terms.length
    ? `<div class="facts">Совпало: ${terms.map((t) => `<mark>${esc(t)}</mark>`).join(", ")}</div>` : "";
  const moreHtml = (it.synopsis || "").length > 220
    ? `<button type="button" class="linkbtn" data-act="more" data-uid="${esc(it.uid)}" aria-expanded="false">показать полностью</button>` : "";
  return `<article class="card${picked ? " sel" : ""}" data-uid="${esc(it.uid)}" aria-labelledby="t-${esc(it.uid)}">
    <div class="card-top">
      ${posterHtml(it, h.rank)}
      <div>
        <h3 id="t-${esc(it.uid)}">${esc(it.title)}</h3>
        <div class="meta">
          <span class="badge badge-kind">${esc(kindText(it.kind))}</span>
          <span class="facts">${esc(yearsText(it))}</span>
          <span class="facts">${esc(it.country || "страна не указана")}</span>
          <span class="facts">${esc(ageText(it.age))}</span>
          <span class="rating" title="Рейтинг в Иви">★ ${esc(ratingText(it.rating))}</span>
        </div>
        <div class="meta">${genresHtml || '<span class="facts">жанры не указаны</span>'}</div>
        <p class="syn" id="syn-${esc(it.uid)}">${highlightHtml(it.synopsis || "Описание отсутствует", terms)}</p>
        ${moreHtml}
        ${matchedHtml}
        <div class="card-act">${openHtml}
          <label class="cmp-check"><input type="checkbox" data-act="pick" data-uid="${esc(it.uid)}"${picked ? " checked" : ""}> сравнить</label>
        </div>
      </div>
    </div>
    <ul class="reasons" aria-label="Почему предложено">${reasonsHtml || '<li><span class="ico">?</span><div class="facts">Причины не предоставлены</div></li>'}</ul>
    ${partsHtml}
  </article>`;
}

/* ------------------------------------------------------------ панель «как понял» */
function constraintChipsHtml(plan) {
  const c = plan.constraints || {};
  const chips = [];
  for (const [key, [label, neg]] of Object.entries(FIELD_LABELS)) {
    for (const v of c[key] || []) {
      const val = key === "kinds" ? (KIND_RU[v] || v) : v;
      chips.push(`<span class="chip-f${neg ? " neg" : ""}"><b>${esc(label)}</b>${esc(val)}</span>`);
    }
  }
  if (c.year_min != null || c.year_max != null) {
    const t = c.year_min != null && c.year_max != null ? `${c.year_min}–${c.year_max}`
      : c.year_min != null ? `с ${c.year_min}` : `до ${c.year_max}`;
    chips.push(`<span class="chip-f"><b>Годы</b>${esc(t)}</span>`);
  }
  if (c.age_max != null) chips.push(`<span class="chip-f"><b>Возраст</b>до ${esc(c.age_max)}+</span>`);
  if (c.rating_min != null) chips.push(`<span class="chip-f"><b>Рейтинг</b>от ${esc(c.rating_min)}</span>`);
  if (c.sort) chips.push(`<span class="chip-f"><b>Сортировка</b>${esc(c.sort)}</span>`);
  for (const t of plan.must_terms || []) chips.push(`<span class="chip-f"><b>В сюжете</b>${esc(t)}</span>`);
  for (const t of plan.not_terms || []) chips.push(`<span class="chip-f neg"><b>Не в сюжете</b>${esc(t)}</span>`);
  return chips.join("");
}

function sidePanelHtml(d) {
  const plan = d.plan || {};
  const trace = d.trace || {};
  const strat = plan.strategy || "filter";
  const semUsed = trace.semantic_used != null ? !!trace.semantic_used : strat !== "filter";
  const chipsHtml = constraintChipsHtml(plan);
  const unparsedHtml = (plan.unparsed || []).map((t) => `<span class="chip-f unk">${esc(t)}</span>`).join("");
  const reasonsHtml = (plan.reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");

  const timings = trace.timings_ms || {};
  const entries = Object.entries(timings).filter(([, v]) => typeof v === "number");
  const max = Math.max(1e-9, ...entries.filter(([k]) => k !== "total").map(([, v]) => v), 0);
  const barsHtml = entries.map(([k, v]) => {
    const w = k === "total" ? 100 : Math.max(2, Math.round((v / max) * 100));
    return `<div class="bar-row"><span>${esc(STAGE_RU[k] || k)}</span><div class="bar"><i style="width:${esc(w)}%"></i></div><span>${esc(fmtMs(v))}</span></div>`;
  }).join("");

  const nAfter = trace.n_after_filters, nAll = trace.n_catalog;
  const funnelHtml = nAfter != null
    ? `<div class="funnel">${nAll != null ? `<span>каталог <b>${esc(nAll)}</b></span><span aria-hidden="true">→</span>` : ""}<span>после фильтров <b>${esc(nAfter)}</b></span><span aria-hidden="true">→</span><span>показано <b>${esc((d.hits || []).length)}</b></span></div>` : "";

  const rest = Object.fromEntries(Object.entries(trace).filter(([k]) => k !== "timings_ms"));
  return `
  <div class="panel" id="understood">
    <h3>Как агент понял запрос</h3>
    <div><span class="badge badge-strat">стратегия: ${esc(strat)}</span> <span class="muted small">${esc(STRATEGY_RU[strat] || "")}</span></div>
    <p class="small muted" style="margin:8px 0 0">${esc(STRATEGY_WHY[strat] || "")}</p>
    <div class="semantic-state ${semUsed ? "on" : "off"}">Дорогой смысловой поиск: <b>${semUsed ? "использован" : "не использован"}</b></div>
    <h4>Извлечённые условия</h4>
    <div>${chipsHtml || '<span class="muted small">Жёстких фильтров не найдено</span>'}</div>
    ${unparsedHtml ? `<h4>Не удалось разобрать</h4><div>${unparsedHtml}</div>` : ""}
    ${plan.semantic_text ? `<h4>Для смыслового поиска</h4><div class="small">«${esc(plan.semantic_text)}»</div>` : ""}
    <h4>Решения роутера</h4>
    ${reasonsHtml ? `<ul class="small">${reasonsHtml}</ul>` : '<span class="muted small">нет данных</span>'}
  </div>
  <div class="panel" id="trace">
    <h3>Трассировка${d.took_ms != null ? ` · ${esc(fmtMs(d.took_ms))}` : ""}</h3>
    ${funnelHtml}
    ${barsHtml ? `<h4>Время по этапам</h4><div class="bars">${barsHtml}</div>` : '<span class="muted small">Тайминги не переданы</span>'}
    <details class="raw"><summary>Сырой trace и plan (JSON)</summary><pre>${esc(JSON.stringify({ trace: rest, timings_ms: timings, plan }, null, 1))}</pre></details>
  </div>`;
}

/* ------------------------------------------------------------ блок обогащения */
function enrichHtml(d) {
  const items = [];
  for (const h of d.hits || []) for (const r of h.reasons || []) if (isEnrich(r)) items.push([h, r]);
  if (!items.length) {
    return `<div class="enrich-box none"><h3>Что дало обогащение</h3>
      <div class="small muted">В этой выдаче причин с источником <code>enrich:</code> нет: ответ построен только по полям каталога.</div></div>`;
  }
  const nItems = new Set(items.map(([h]) => h.item.uid)).size;
  const lis = items.slice(0, 12).map(([h, r]) => `<li><b>${esc(h.item.title)}</b>: ${highlightHtml(r.text, h.matched_terms)}<br>${sourceHtml(r)}</li>`).join("");
  return `<div class="enrich-box"><h3>Что дало обогащение</h3>
    <div class="small">Дополнительные данные повлияли на ${esc(nItems)} из ${esc((d.hits || []).length)} вариантов (${esc(items.length)} причин):</div>
    <ul>${lis}</ul></div>`;
}

/* ------------------------------------------------------------ пустой результат */
function emptyHtml(d) {
  const trace = d.trace || {};
  const plan = d.plan || {};
  const chips = constraintChipsHtml(plan);
  const nAfter = trace.n_after_filters, nAll = trace.n_catalog;
  const passHtml = nAfter != null
    ? `<p>Фильтры прошли <b>${esc(nAfter)}</b>${nAll != null ? ` из ${esc(nAll)}` : ""} позиций каталога${nAfter > 0 ? ", но сюжетное условие не подтвердилось ни для одной" : ""}.</p>` : "";
  return `<div class="empty">
    <div class="big" aria-hidden="true">🔍</div>
    <h2>Подходящих вариантов не найдено</h2>
    <p>${esc(d.message || "По вашему запросу в каталоге ничего не нашлось.")}</p>
    ${passHtml}
    ${chips ? `<div>${chips}</div>` : ""}
    <div class="tips"><h4>Что можно сделать</h4><ul>
      <li>Ослабьте условия: уберите год, страну или возрастное ограничение.</li>
      <li>Опишите сюжет другими словами или проще: «про зомби», «про бокс».</li>
      <li>Агент отвечает только по каталогу Иви: фильмов вне каталога, актёров и режиссёров он не знает.</li>
    </ul></div>
    <div class="chips-row" id="empty-ex" style="justify-content:center"></div>
  </div>`;
}

/* ------------------------------------------------------------ рендер */
function render(d) {
  STATE.data = d;
  STATE.picked.clear();
  updateCompareBar();
  $("stub-badge").hidden = !d.stub;
  const parts = [];
  const warnHtml = (d.warnings || []).length
    ? `<ul class="warns" aria-label="Предупреждения">${d.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : "";
  parts.push(`<div class="summary">${d.stub ? '<span class="badge badge-stub">заглушка</span> ' : ""}<div class="msg">${esc(d.message)}</div>${warnHtml}</div>`);
  if (d.empty || !(d.hits || []).length) {
    parts.push(emptyHtml(d));
  } else {
    parts.push(enrichHtml(d));
    parts.push(`<div class="cards">${d.hits.map(cardHtml).join("")}</div>`);
  }
  $("results").innerHTML = parts.join("");
  $("side").innerHTML = sidePanelHtml(d);
  $("layout").hidden = false;
  const ex = $("empty-ex");
  if (ex) fillExamples(ex, EXAMPLES.slice(0, 5));
}

/* ------------------------------------------------------------ сравнение */
function updateCompareBar() {
  const n = STATE.picked.size;
  $("compare-bar").hidden = n === 0;
  $("compare-info").textContent = n < 2 ? `Выбрано: ${n}. Отметьте ещё ${2 - n} для сравнения` : `Выбрано для сравнения: ${n}`;
  $("compare-open").disabled = n < 2;
}
function togglePick(uid, box) {
  if (box.checked) {
    if (STATE.picked.size >= MAX_CMP) { box.checked = false; $("status").textContent = `Можно сравнить не больше ${MAX_CMP} вариантов.`; return; }
    const h = STATE.data.hits.find((x) => x.item.uid === uid);
    if (h) STATE.picked.set(uid, h);
  } else STATE.picked.delete(uid);
  const card = box.closest(".card");
  if (card) card.classList.toggle("sel", box.checked);
  updateCompareBar();
}
function compareHtml() {
  const hs = [...STATE.picked.values()];
  const best = Math.max(...hs.map((h) => h.item.rating == null ? -1 : h.item.rating));
  const row = (label, fn) => `<tr><th scope="row">${esc(label)}</th>${hs.map((h) => `<td>${fn(h)}</td>`).join("")}</tr>`;
  const reasonsCell = (h) => `<ul>${(h.reasons || []).map((r) => `<li class="${isEnrich(r) ? "enr" : ""}">${highlightHtml(r.text, h.matched_terms)}${isEnrich(r) ? " <span class=\"badge badge-enr\">обогащение</span>" : ""}</li>`).join("") || "<li>нет</li>"}</ul>`;
  return `<table class="cmp"><thead><tr><th scope="col"><span class="sr">Поле</span></th>${hs.map((h) => `<th scope="col">#${esc(h.rank)} ${esc(h.item.title)}</th>`).join("")}</tr></thead><tbody>
    ${row("Тип", (h) => esc(kindText(h.item.kind)))}
    ${row("Год(ы)", (h) => esc(yearsText(h.item)))}
    ${row("Страна", (h) => esc(h.item.country || "не указана"))}
    ${row("Жанры", (h) => esc((h.item.genres || []).join(", ") || "—"))}
    ${row("Возраст", (h) => esc(ageText(h.item.age)))}
    ${row("Рейтинг", (h) => `<span class="${h.item.rating === best && best >= 0 ? "best" : ""}">${esc(ratingText(h.item.rating))}</span>`)}
    ${row("Балл агента", (h) => esc(Number(h.score).toFixed(3)))}
    ${row("Совпавшие термины", (h) => esc((h.matched_terms || []).join(", ") || "—"))}
    ${row("Причины", reasonsCell)}
    ${row("Источник", (h) => safeUrl(h.item.url) ? `<a href="${esc(safeUrl(h.item.url))}" target="_blank" rel="noopener noreferrer">Открыть на Иви ↗</a>` : "—")}
  </tbody></table>`;
}

/* ------------------------------------------------------------ история и примеры */
let EXAMPLES = [];
function loadHistory() { try { return JSON.parse(localStorage.getItem(HIST_KEY)) || []; } catch (e) { return []; } }
function saveHistory(q) {
  try {
    const h = [q, ...loadHistory().filter((x) => x !== q)].slice(0, 12);
    localStorage.setItem(HIST_KEY, JSON.stringify(h));
  } catch (e) { /* localStorage недоступен */ }
  renderHistory();
}
function renderHistory() {
  const box = $("history");
  const h = loadHistory();
  box.hidden = !h.length;
  if (!h.length) return;
  box.innerHTML = `<span class="chips-label">История:</span>` +
    h.map((q) => `<button type="button" class="chip" data-q="${esc(q)}">${esc(q)}</button>`).join("") +
    `<button type="button" class="btn-ghost" id="hist-clear">очистить</button>`;
}
function fillExamples(box, list) {
  box.innerHTML = (box.id === "examples" ? `<span class="chips-label">Попробуйте:</span>` : "") +
    list.map((e) => `<button type="button" class="chip" data-q="${esc(e.query)}">${esc(e.query)}${e.type ? `<small>${esc(e.type)}</small>` : ""}</button>`).join("");
}

/* ------------------------------------------------------------ поиск */
let reqSeq = 0;
async function runSearch(q) {
  q = (q || "").trim();
  if (!q) { $("q").focus(); return; }
  $("q").value = q;
  STATE.lastQuery = q;
  const seq = ++reqSeq;
  const status = $("status");
  status.className = "status";
  status.innerHTML = `<span class="spinner" aria-hidden="true"></span>Ищу: «${esc(q)}»…`;
  $("go").disabled = true;
  try {
    const res = await fetch("/api/search", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, k: Number($("k").value) }),
    });
    let data = null;
    try { data = await res.json(); } catch (e) { /* не JSON */ }
    if (seq !== reqSeq) return;
    if (!res.ok || !data || data.error) throw new Error((data && data.error) || `Сервер ответил ${res.status}`);
    status.textContent = "";
    render(data);
    saveHistory(q);
    $("results").focus({ preventScroll: true });
    if (window.innerWidth < 1000) $("results").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    if (seq !== reqSeq) return;
    status.className = "status err";
    status.innerHTML = `<b>Не удалось получить ответ.</b> ${esc(e.message === "Failed to fetch" ? "Нет связи с сервером. Проверьте, что он запущен." : e.message)} <button type="button" class="btn-ghost" id="retry">Повторить</button>`;
  } finally {
    if (seq === reqSeq) $("go").disabled = false;
  }
}

/* ------------------------------------------------------------ события */
document.addEventListener("click", (e) => {
  const t = e.target.closest("[data-q],[data-act],#retry,#hist-clear");
  if (!t) return;
  if (t.dataset.q != null) { runSearch(t.dataset.q); return; }
  if (t.id === "retry") { runSearch(STATE.lastQuery); return; }
  if (t.id === "hist-clear") { try { localStorage.removeItem(HIST_KEY); } catch (er) { /* ok */ } renderHistory(); return; }
  if (t.dataset.act === "more") {
    const p = $("syn-" + t.dataset.uid);
    const open = p.classList.toggle("open");
    t.textContent = open ? "свернуть" : "показать полностью";
    t.setAttribute("aria-expanded", String(open));
  }
});
document.addEventListener("change", (e) => {
  const t = e.target;
  if (t.dataset && t.dataset.act === "pick") togglePick(t.dataset.uid, t);
});
$("form").addEventListener("submit", (e) => { e.preventDefault(); runSearch($("q").value); });
$("compare-open").addEventListener("click", () => {
  $("cmp-body").innerHTML = compareHtml();
  const dlg = $("compare-dlg");
  if (dlg.showModal) dlg.showModal(); else dlg.setAttribute("open", "");
  $("cmp-close").focus();
});
$("cmp-close").addEventListener("click", () => $("compare-dlg").close());
$("compare-dlg").addEventListener("click", (e) => { if (e.target === e.currentTarget) e.currentTarget.close(); });
$("compare-clear").addEventListener("click", () => {
  STATE.picked.clear();
  document.querySelectorAll(".card.sel").forEach((c) => { c.classList.remove("sel"); const b = c.querySelector("input[data-act=pick]"); if (b) b.checked = false; });
  updateCompareBar();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && !/^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName)) { e.preventDefault(); $("q").focus(); }
});

/* ------------------------------------------------------------ старт */
(async function init() {
  renderHistory();
  try {
    const r = await (await fetch("/api/examples")).json();
    EXAMPLES = r.examples || [];
  } catch (e) { EXAMPLES = []; }
  fillExamples($("examples"), EXAMPLES);
  try {
    const h = await (await fetch("/api/health")).json();
    $("status-dot").textContent = h.status === "ok" ? "сервер на связи" : "";
    if (h.stub) $("stub-badge").hidden = false;
  } catch (e) { $("status-dot").textContent = "сервер недоступен"; }
  const q0 = new URLSearchParams(location.search).get("q");
  if (q0) runSearch(q0);
  $("q").focus();
})();
