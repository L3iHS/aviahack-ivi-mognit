import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Card, Details, Modal } from './Cards';
import { conditions, fetchSearch, readHistory, writeHistory } from './search';
import './style.css';

const wallImages = Object.keys(import.meta.glob('/public/wall/*.jpg')).map(p => p.replace('/public', ''));
function newId() {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
}

const ratios = ['2/3', '3/4', '1/1', '4/5', '2/3', '5/6'];
const examples = [
  ['Тема', 'Французский боевик про угнанный истребитель'],
  ['Жанр', 'Французские комедии после 2020 года'],
  ['Актёр', 'Боевики с Бенуа Мажимелем'],
  ['Настроение', 'Хочу поплакать'],
];

const Wall = React.memo(function Wall({ shapes }) {
  return <div className="bg" aria-hidden="true"><div className="wall" id={shapes ? 'wallShapes' : 'wall'}>
    {Array.from({ length: 9 }, (_, c) => <div key={c} className={'col' + (c % 2 ? ' rev' : '')}><div className="track"
      style={{ '--d': (150 + (c % 4) * 30) + 's', '--o': '-' + (c * 7 % 40) + 's' }}>
      {Array.from({ length: 16 }, (_, n) => {
        const k = n % 8;
        const style = { aspectRatio: ratios[(c * 2 + k * 3) % ratios.length] };
        return shapes ? <div key={n} className="it sh" style={style}/> : <img key={n} className="it" alt="" style={style} src={wallImages[(c * 5 + k * 7) % wallImages.length]}/>;
      })}</div></div>)}</div></div>;
});

function SearchBox({ id, value, change, submit, pending, large }) {
  return <form className={'search' + (large ? ' bigsearch' : '')} onSubmit={e => { e.preventDefault(); submit(value); }}>
    <label className="sr" htmlFor={id}>Что хотите посмотреть?</label>
    <input id={id} autoComplete="off" maxLength={500} value={value} onChange={e => change(e.target.value)}
      placeholder={large ? 'Например: спокойный детектив до полутора часов' : 'Уточнить подборку…'}/>
    <button className="go" type="submit" disabled={pending || !value.trim()}>Найти</button></form>;
}

function BuildInfo({ snapshot }) {
  const [label, setLabel] = useState('Проверяем сборку…');
  useEffect(() => {
    const abort = new AbortController();
    fetch('/api/health', { signal: abort.signal, cache: 'no-store' })
      .then(r => r.json()).then(info => {
        if (info.service !== 'ivi-foundation' || info.ui !== 'seans') {
          setLabel('Открыт другой сервер');
          return;
        }
        const modes = [['scene_fts', 'FTS'], ['scene_e5', 'E5 сцен'], ['plot_e5', 'E5 сюжетов']];
        const active = modes.filter(([key]) => info.modes[key] === 'active').map(([, name]) => name);
        setLabel(['Сеанс ' + info.build, 'Каталог', ...active,
          ...(validSnapshot(info.snapshot_id) ? ['Снимок ' + info.snapshot_id.slice(0, 12)] : [])].join(' · '));
      }).catch(() => { if (!abort.signal.aborted) setLabel('Сборка недоступна'); });
    return () => abort.abort();
  }, [snapshot]);
  const savedId = snapshot?.response?.snapshot_id;
  return <div className="build-info"><span>Текущий сервер: {label}</span>{snapshot && <span> · {validSnapshot(savedId)
    ? <span title={savedId}>Снимок сохранённого ответа: {savedId.slice(0, 12)}</span>
    : <>{snapshot.observedBuild ? `После сохранённого ответа сервер сообщил сборку ${snapshot.observedBuild}` : 'Сборка сохранённого ответа неизвестна'} · Версия данных не определена</>}</span>}</div>;
}

function validSnapshot(value) { return typeof value === 'string' && /^[0-9a-f]{64}$/.test(value); }

function App() {
  const [history, setHistory] = useState(readHistory);
  const [snapshot, setSnapshot] = useState(null);
  const [pending, setPending] = useState(null);
  const [error, setError] = useState(null);
  const [draft, setDraft] = useState('');
  const [panel, setPanel] = useState(null);
  const controller = useRef(null);
  const opener = useRef(null);
  function openPanel(value, button) {
    opener.current = button;
    setPanel(value);
  }
  function closePanel() {
    setPanel(null);
    requestAnimationFrame(() => opener.current?.focus());
  }
  const moreTarget = useRef(null);
  const pageEnd = useRef(null);
  const response = snapshot?.response;
  const showResults = Boolean(snapshot || pending || error);
  const groups = conditions(response);
  const chips = [...(groups.strict || []), ...(groups.preferences || []), ...(groups.situation || [])];

  useLayoutEffect(() => { document.body.classList.toggle('has-results', showResults); }, [showResults]);
  useEffect(() => { writeHistory(history); }, [history]);
  useEffect(() => () => controller.current?.abort(), []);
  useLayoutEffect(() => {
    if (moreTarget.current != null) {
      document.querySelectorAll('.featured button, .grid button')[moreTarget.current]?.focus();
      moreTarget.current = null;
    }
  }, [snapshot]);

  useEffect(() => {
    if (!response?.next_cursor || pending || error || panel) return;
    let lastY = window.scrollY;
    function loadNearEnd() {
      const target = pageEnd.current;
      if (!target || target.contains(document.activeElement) || controller.current) return;
      if (target.getBoundingClientRect().top <= window.innerHeight + 120) nextPage(false);
    }
    function onScroll() {
      const currentY = window.scrollY;
      if (currentY > lastY) loadNearEnd();
      lastY = currentY;
    }
    // A short first page can already fit inside a desktop viewport.
    function onWheel(event) {
      if (event.deltaY > 0) loadNearEnd();
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('wheel', onWheel, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('wheel', onWheel);
    };
  }, [snapshot, pending, error, panel]);

  function reset() {
    moreTarget.current = null;
    controller.current?.abort();
    controller.current = null;
    setPending(null); setError(null); setPanel(null); setDraft('');
  }

  function home() {
    reset(); setSnapshot(null);
    requestAnimationFrame(() => document.getElementById('landingQuery')?.focus());
  }

  async function run(request, base = null, focusNew = false) {
    controller.current?.abort();
    const active = new AbortController();
    controller.current = active;
    setPending(request); setError(null); setPanel(null);
    try {
      const data = await fetchSearch(request, active.signal);
      if (active.signal.aborted) return;
      let observedBuild = null;
      if (!base) {
        try {
          const health = await fetch('/api/health', { signal: active.signal, cache: 'no-store' }).then(r => r.ok ? r.json() : null);
          if (health?.service === 'ivi-foundation' && typeof health.build === 'string') observedBuild = health.build;
        } catch { /* The answer remains usable without server identification. */ }
        if (active.signal.aborted) return;
      }
      let next;
      if (base) {
        if (validSnapshot(base.response.snapshot_id) && data.snapshot_id !== base.response.snapshot_id) throw new Error('snapshot_mismatch');
        const seen = new Set(base.response.hits.map(hit => hit.item.uid));
        const extra = data.hits.filter(hit => {
          if (seen.has(hit.item.uid)) return false;
          seen.add(hit.item.uid);
          return true;
        });
        if (data.next_cursor === request.cursor) throw new Error('cursor_unavailable');
        next = { ...base, response: { ...base.response, hits: [...base.response.hits, ...extra], next_cursor: data.next_cursor } };
        if (focusNew && extra.length && !document.querySelector('dialog[open]')) moreTarget.current = base.response.hits.length;
      } else {
        next = { id: newId(), conversation: request.conversation_id, query: request.query,
          inputContext: request.context, response: data, observedBuild };
      }
      setSnapshot(next);
      setHistory(entries => base
        ? entries.map(entry => entry.id === next.id ? next : entry)
        : [next, ...entries.filter(entry => entry.id !== next.id)].slice(0, 40));
      if (!base) setDraft('');
    } catch (err) {
      if (!active.signal.aborted) setError({ request, base, expired: ['cursor_unavailable', 'snapshot_mismatch'].includes(err.message) });
    } finally {
      if (controller.current === active) { controller.current = null; setPending(null); }
    }
  }

  function submit(text) {
    const query = text.trim();
    if (!query || (pending && !pending.cursor)) return;
    const previous = snapshot;
    const request = { query, k: 3, conversation_id: previous?.conversation || newId() };
    if (previous?.response.context != null) request.context = { ...previous.response.context, refine: true };
    run(request);
    window.scrollTo(0, 0);
  }

  function nextPage(focusNew) {
    if (controller.current || !response?.next_cursor) return;
    const request = { query: snapshot.query, k: 3, conversation_id: snapshot.conversation, cursor: response.next_cursor };
    if (validSnapshot(response.snapshot_id)) request.snapshot_id = response.snapshot_id;
    if (response.context != null) request.context = response.context;
    run(request, snapshot, focusNew);
  }

  function rerun(entry) {
    const request = { query: entry.query, k: 3, conversation_id: newId() };
    if (entry.inputContext != null) request.context = entry.inputContext;
    run(request);
    window.scrollTo(0, 0);
  }

  function restore(entry) { reset(); setSnapshot(entry); window.scrollTo(0, 0); }
  const box = { value: draft, change: setDraft, submit, pending: Boolean(pending && !pending.cursor) };
  const pageBusy = pending?.cursor != null;
  const showSnapshot = snapshot && (!pending || pageBusy) && (!error || error.base);
  const empty = response?.status === 'no_results' || (!response?.status && response?.empty);
  const steps = history.filter(e => e.conversation === snapshot?.conversation).reverse();

  return <><Wall shapes={showResults}/><header className="bar"><div className="wrap bar-in">
    <button className="brand" onClick={home} aria-label="Сеанс — новый поиск"><span className="logo" aria-hidden="true"><svg viewBox="0 0 14 14" fill="#fff"><path d="M3 1.5v11l9.5-5.5z"/></svg></span></button>
    {showResults && <button className="new-search" onClick={home}>Новый поиск</button>}
    {showSnapshot && chips.length > 0 && <button className="und on" onClick={e => openPanel('conditions', e.currentTarget)} aria-label="Как я понял запрос"><span aria-hidden="true">✦</span><span className="label">Понял так</span></button>}
    {showResults && <SearchBox {...box} id="topQuery"/>}
    <div className="hchips">{showSnapshot && chips.slice(0, 3).map((s, i) => <span className="chip" key={i}>{s}</span>)}</div>
    <button className="iconbtn" aria-label="История поисков" onClick={e => openPanel('history', e.currentTarget)}><svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><path d="M2.5 8a5.5 5.5 0 1 0 1.6-3.9M2.5 2.5v2.5H5M8 5v3l2 1.5"/></svg><span className="label">История</span></button>
  </div></header>
  <BuildInfo snapshot={snapshot}/>
  {!showResults && <main className="landing"><div className="wrap land-in"><h1>Опишите вечер — <em>мы подберём кино</em></h1>
    <p>Название, актёр, сцена или настроение — просто напишите, как есть.</p><SearchBox {...box} id="landingQuery" large/>
    <div className="examples">{examples.map(([category, query]) => <button className="ex" key={query} onClick={() => { setDraft(query); document.getElementById('landingQuery').focus(); }}>
      <span className="cat">{category}</span><span className="txt">{query}</span></button>)}</div></div></main>}
  {showResults && <main className="results wrap">
    {showSnapshot && <nav className="ribbon" aria-label="Шаги поиска">{steps.map(entry => <button key={entry.id} className="step" aria-current={entry.id === snapshot.id ? 'step' : undefined} onClick={() => restore(entry)}>{entry.query}</button>)}</nav>}
    {pending && !pageBusy && <div role="status" className="loadline"><span className="spin"/>Ищем в каталоге Иви</div>}
    {pending && !pageBusy && <div className="featured skeleton" aria-hidden="true"><div className="sk"/><div className="sk"/><div className="sk"/></div>}
    {error && !error.base && <section className="empty" role="alert"><h2>Не удалось выполнить поиск</h2><p>{error.request.query}</p><button className="btn" onClick={() => run(error.request)}>Повторить</button></section>}
    {showSnapshot && <>
      {empty && <div className="empty"><h2>{response.message || 'В текущей подборке ничего не нашли'}</h2>
        {response.trace?.why_empty === 'no_supported_match' && <p>Попробуйте добавить деталь сцены, актёра или год.</p>}
        {response.suggestions?.map(option => <button key={option.query} className="btn" onClick={() => submit(option.query)}>{option.label}</button>)}
      </div>}
      {response.message && !empty && !response.clarification && <div className="caption" role="status"><span className="av" aria-hidden="true">▶</span><p>{response.message}</p></div>}
      {response.warnings?.map((warning, i) => <p key={i} className="warning">{warning}</p>)}
      {response.clarification && <section className="sec"><h2>{response.clarification.question}</h2><div className="chips">{response.clarification.options?.map(option => <button key={option} className="btn" onClick={() => submit(option)}>{option}</button>)}</div></section>}
      <div className="featured">{response.hits.slice(0, 3).map((hit, i) => <Card key={hit.item.uid} hit={hit} index={i} diverse={response.trace?.strategy === 'open_tone_selection'} open={e => openPanel(hit, e.currentTarget)}/>)}</div>
      {!empty && response.suggestions?.length > 0 && <section className="sec"><h2>Что хочется посмотреть?</h2><div className="chips">{response.suggestions.map(option => <button key={option.query} className="btn" onClick={() => submit(option.query)}>{option.label}</button>)}</div></section>}
      {response.hits.length > 3 && <section className="sec"><div className="sec-h"><h2>Ещё варианты</h2></div><div className="grid">{response.hits.slice(3).map((hit, i) => <Card key={hit.item.uid} hit={hit} index={i + 3} open={e => openPanel(hit, e.currentTarget)}/>)}</div></section>}
      <div role="status" className={pageBusy ? 'loadline' : 'sr'}>{pageBusy ? 'Загружаем ещё варианты…' : `Показано вариантов: ${response.hits.length}`}</div>
      {error?.base ? <section className="empty" role="alert">
        <h2>{error.expired ? 'Страница подборки устарела' : 'Не удалось загрузить ещё варианты'}</h2>
        <button className="btn" onClick={() => error.expired ? rerun(error.base) : run(error.request, error.base, true)}>{error.expired ? 'Рассчитать подборку заново' : 'Повторить'}</button>
      </section> : response.next_cursor != null && <div ref={pageEnd}><button className="btn more-results" aria-disabled={pageBusy} onClick={() => nextPage(true)}>Показать ещё</button></div>}
    </>}
  </main>}
  {showResults && <div className="mobbar"><SearchBox {...box} id="mobileQuery"/></div>}
  {panel === 'history' && <Modal title="История поисков" drawer close={closePanel}>
    {!history.length && <p className="history-empty">Здесь появятся ваши подборки. Начните поиск, чтобы сохранить результат.</p>}
    <div className="history-list">{history.map(entry => <div className="history-row" key={entry.id}>
      <button className="history-query" onClick={() => restore(entry)} title={entry.query}>{entry.query}</button>
      <div className="history-actions"><button className="history-action" aria-label={'Повторить поиск: ' + entry.query} onClick={() => rerun(entry)}>Повторить</button>
      <button className="history-delete" aria-label={'Удалить из истории: ' + entry.query} onClick={() => {
        setHistory(entries => entries.filter(item => item.id !== entry.id));
        requestAnimationFrame(() => document.querySelector('dialog.drawer .close')?.focus());
      }}>Удалить</button></div></div>)}</div></Modal>}
  {panel === 'conditions' && <Modal title="Как я понял запрос" close={closePanel}>{[['Обязательно', groups.strict], ['Желательно', groups.preferences], ['Ситуация', groups.situation]].map(([label, items]) => items?.length > 0 && <section key={label}><h3>{label}</h3><div className="chips">{items.map((s, i) => <span className="chip" key={i}>{s}</span>)}</div></section>)}</Modal>}
  {panel?.item && <Details hit={panel} close={closePanel}/>}
  </>;
}

createRoot(document.getElementById('root')).render(<App/>);
