import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Card, Details, Modal } from './Cards';
import { conditions, fetchSearch, readHistory, writeHistory } from './search';
import Discussion, { answerText, ChatIcon, discussionFor } from './Discussion';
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
  ['Настроение', 'Что-то уютное на вечер'],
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

function SearchBox({ value, change, submit }) {
  return <form className="search" role="search" onSubmit={e => { e.preventDefault(); submit(value); }}>
    <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/></svg>
    <label className="sr" htmlFor="catalogQuery">Поиск по всему каталогу</label>
    <input id="catalogQuery" autoComplete="off" maxLength={500} value={value} onChange={e => change(e.target.value)}
      enterKeyHint="search" placeholder="Поиск по всему каталогу"/>
    <button className="go" type="submit" disabled={!value.trim()}>Найти</button></form>;
}

function validSnapshot(value) { return typeof value === 'string' && /^[0-9a-f]{64}$/.test(value); }

function App() {
  const [history, setHistory] = useState(readHistory);
  const [snapshot, setSnapshot] = useState(null);
  const [pending, setPending] = useState(null);
  const [error, setError] = useState(null);
  const [draft, setDraft] = useState('');
  const [chatOpen, setChatOpen] = useState(false);
  const [reply, setReply] = useState('');
  const chatTrigger = useRef(null);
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
  const activeIntents = groups.intents;
  const intentGroups = activeIntents && [
    ['Обязательно', activeIntents.filter(intent => intent.strength === 'must' && !['situation', 'other_requirement'].includes(intent.kind))],
    ['Желательно', activeIntents.filter(intent => intent.strength === 'prefer' && !['situation', 'other_requirement'].includes(intent.kind))],
    ['Ситуация', activeIntents.filter(intent => intent.kind === 'situation')],
    ['Не могу проверить', activeIntents.filter(intent => intent.kind === 'other_requirement')],
    ['Снятые условия', groups.intents_removed || []],
  ];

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
    if (!response?.next_cursor || pending || error || panel || (chatOpen && matchMedia('(max-width: 760px)').matches)) return;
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
      if (event.target.closest?.('#discussion')) return;
      if (event.deltaY > 0) loadNearEnd();
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('wheel', onWheel, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('wheel', onWheel);
    };
  }, [snapshot, pending, error, panel, chatOpen]);

  function reset() {
    moreTarget.current = null;
    controller.current?.abort();
    controller.current = null;
    setPending(null); setError(null); setPanel(null); setDraft(''); setChatOpen(false); setReply('');
  }

  function home() {
    reset(); setSnapshot(null);
    requestAnimationFrame(() => document.getElementById('catalogQuery')?.focus());
  }

  async function run(request, base = null, focusNew = false, previousTurns = []) {
    controller.current?.abort();
    const active = new AbortController();
    controller.current = active;
    setPending(request); setError(null); setPanel(null);
    try {
      const data = await fetchSearch(request, active.signal);
      if (active.signal.aborted) return;
      let next;
      const keepsSelection = data.selection_unchanged === true && request.context?.refine && snapshot?.conversation === request.conversation_id;
      if (keepsSelection) {
        next = { ...snapshot, discussion: [...previousTurns, { query: request.query, answer: data.message,
          sources: data.assistant_sources, mode: data.assistant_mode, selectionUnchanged: true }] };
      } else if (base) {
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
          inputContext: request.context, response: data,
          discussion: [...previousTurns, { query: request.query, answer: answerText(data),
            sources: data.assistant_sources, mode: data.assistant_mode }] };
      }
      setSnapshot(next);
      setHistory(entries => base || keepsSelection
        ? entries.map(entry => entry.id === next.id ? next : entry)
        : [next, ...entries.filter(entry => entry.id !== next.id)].slice(0, 40));
    } catch (err) {
      if (!active.signal.aborted) setError({ request, base, previousTurns, expired: ['cursor_unavailable', 'snapshot_mismatch'].includes(err.message) });
    } finally {
      if (controller.current === active) { controller.current = null; setPending(null); }
    }
  }

  function searchCatalog(text) {
    const query = text.trim();
    if (!query) return;
    reset(); setSnapshot(null);
    run({ query, k: 3, conversation_id: newId() });
    window.scrollTo(0, 0);
    document.getElementById('catalogQuery')?.focus({ preventScroll: true });
  }

  function refine(text) {
    const query = text.trim();
    if (!query || !snapshot?.response.context || (pending && !pending.cursor)) return;
    setReply(''); setChatOpen(true);
    run({ query, k: 3, conversation_id: snapshot.conversation, context: { ...snapshot.response.context, refine: true } },
      null, false, discussionFor(snapshot));
  }

  function closeChat() {
    setChatOpen(false);
    requestAnimationFrame(() => chatTrigger.current?.focus({ preventScroll: true }));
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
    reset(); setSnapshot(null);
    const turns = discussionFor(entry);
    const selectionTurn = turns.findLastIndex(turn => !turn.selectionUnchanged);
    run(request, null, false, turns.slice(0, selectionTurn));
    window.scrollTo(0, 0);
  }

  function restore(entry) { reset(); setSnapshot(entry); window.scrollTo(0, 0); }
  const pageBusy = pending?.cursor != null;
  const chatBusy = !pageBusy && pending?.context?.refine && snapshot?.conversation === pending.conversation_id ? pending : null;
  const chatFailure = error && !error.base && snapshot?.conversation === error.request.conversation_id && error.request.context?.refine ? error : null;
  const showSnapshot = snapshot && (!pending || pageBusy || chatBusy) && (!error || error.base || chatFailure);
  const empty = response?.status === 'no_results' || (!response?.status && response?.empty);
  const canChat = Boolean(showSnapshot && response?.context);
  const needsReply = response?.clarification && !response.clarification.options?.length;
  const openChatLabel = needsReply ? 'Уточнить запрос' : 'Обсудить подборку';
  const collectionTitle = snapshot && discussionFor(snapshot)[0]?.query;
  const retry = () => run(error.request, error.base, false, error.previousTurns);

  return <><Wall shapes={showResults}/><header className="bar"><div className="wrap bar-in">
    <button className="brand" onClick={home} aria-label="Сеанс — на главную"><span className="logo" aria-hidden="true"><svg viewBox="0 0 14 14" fill="#fff"><path d="M3 1.5v11l9.5-5.5z"/></svg></span><b>Сеанс</b></button>
    <SearchBox value={draft} change={setDraft} submit={searchCatalog}/>
    <button className="iconbtn" aria-label="История поисков" onClick={e => openPanel('history', e.currentTarget)}><svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><path d="M2.5 8a5.5 5.5 0 1 0 1.6-3.9M2.5 2.5v2.5H5M8 5v3l2 1.5"/></svg><span className="label">История</span></button>
  </div></header>
  {!showResults && <main className="landing"><div className="wrap land-in"><h1>Опишите вечер — <em>мы подберём кино</em></h1>
    <p>Попробуйте поиск по сцене, имени или настроению</p>
    <div className="examples">{examples.map(([category, query]) => <button className="ex" key={query} onClick={() => { setDraft(query); document.getElementById('catalogQuery').focus(); }}>
      <span className="cat">{category}</span><span className="txt">{query}</span></button>)}</div></div><div className="poster-fan" aria-hidden="true">
      {['mayak', 'nebo-nad-ladogoy', 'sezon-dozhdey'].map(name => <img key={name} src={'/wall/' + name + '.jpg'} alt=""/>)}
    </div></main>}
  {showResults && <div className={'workspace' + (canChat && chatOpen ? ' with-chat' : '')}><main className="results wrap">
    {showSnapshot && <header className="collection-head"><div className="collection-meta"><span>Ваша подборка</span>
      {(chips.length > 0 || groups.occasion?.length > 0 || activeIntents?.length > 0 || groups.intents_removed?.length > 0 || groups.uncovered?.length > 0) &&
        <button className="conditions-link" onClick={e => openPanel('conditions', e.currentTarget)} aria-label="Как я понял запрос">Условия поиска ↗</button>}</div>
      <h1>{collectionTitle}</h1>
      {snapshot.query !== collectionTitle && <p className="last-query">Уточнение · {snapshot.query}</p>}
      {canChat && <button ref={chatTrigger} className="discuss" aria-controls="discussion" aria-expanded={chatOpen}
        onClick={() => chatOpen ? closeChat() : setChatOpen(true)}><ChatIcon/>{chatOpen ? 'Скрыть чат' : openChatLabel}</button>}
    </header>}
    {pending && !pageBusy && !chatBusy && <div role="status" className="loadline"><span className="spin"/>Ищем в каталоге Иви</div>}
    {pending && !pageBusy && !chatBusy && <div className="featured skeleton" aria-hidden="true"><div className="sk"/><div className="sk"/><div className="sk"/></div>}
    {error && !error.base && (!chatFailure || !chatOpen) && <section className="empty" role="alert"><h2>Не удалось выполнить поиск</h2><p>{error.request.query}</p><button className="btn" onClick={retry}>Повторить</button></section>}
    {showSnapshot && <>
      {empty && <div className="empty"><h2>{response.message || 'В текущей подборке ничего не нашли'}</h2>
        {response.trace?.why_empty === 'no_supported_match' && <p>Попробуйте добавить деталь сцены, актёра или год.</p>}
        {response.suggestions?.map(option => <button key={option.query} className="btn" onClick={() => refine(option.query)}>{option.label}</button>)}
      </div>}
      {response.message && !empty && !response.clarification && <div className="caption" role="status"><span className="av" aria-hidden="true">▶</span><p>{response.message}</p></div>}
      {response.warnings?.map((warning, i) => <p key={i} className="warning">{warning}</p>)}
      {response.clarification && !chatOpen && <section className="empty" role="status">
        <h2>{response.clarification.question}</h2>
        <div className="chips">{response.clarification.options?.length
          ? response.clarification.options.map(option => <button key={option} className="btn" onClick={() => refine(option)}>{option}</button>)
          : <button className="btn" onClick={() => setChatOpen(true)}>Ответить</button>}</div>
      </section>}
      <div className="featured">{response.hits.slice(0, 3).map((hit, i) => <Card key={`${response.trace_id || response.query}:${hit.item.uid}`} hit={hit} index={i} diverse={response.trace?.strategy === 'open_tone_selection'} open={e => openPanel(hit, e.currentTarget)}/>)}</div>
      {!empty && response.suggestions?.length > 0 && <div className="chips" role="group" aria-label="Уточнить подборку">{response.suggestions.map(option => <button key={option.query} className="btn" onClick={() => refine(option.query)}>{option.label}</button>)}</div>}
      {response.hits.length > 3 && <section className="sec"><div className="sec-h"><h2>Ещё варианты</h2></div><div className="grid">{response.hits.slice(3).map((hit, i) => <Card key={`${response.trace_id || response.query}:${hit.item.uid}`} hit={hit} index={i + 3} open={e => openPanel(hit, e.currentTarget)}/>)}</div></section>}
      <div role="status" className={pageBusy ? 'loadline' : 'sr'}>{pageBusy ? 'Загружаем ещё варианты…' : `Показано вариантов: ${response.hits.length}`}</div>
      {error?.base ? <section className="empty" role="alert">
        <h2>{error.expired ? 'Страница подборки устарела' : 'Не удалось загрузить ещё варианты'}</h2>
        <button className="btn" onClick={() => error.expired ? rerun(error.base) : run(error.request, error.base, true)}>{error.expired ? 'Рассчитать подборку заново' : 'Повторить'}</button>
      </section> : response.next_cursor != null && <div ref={pageEnd}><button className="btn more-results" aria-disabled={pageBusy} onClick={() => nextPage(true)}>Показать ещё</button></div>}
    </>}
  </main>
  {canChat && chatOpen && <Discussion snapshot={snapshot} pending={chatBusy} failure={chatFailure}
    submit={refine} retry={retry} close={closeChat} value={reply} change={setReply}/>}
  </div>}
  {panel === 'history' && <Modal title="История поисков" drawer close={closePanel}>
    {!history.length && <p className="history-empty">Здесь появятся ваши подборки. Начните поиск, чтобы сохранить результат.</p>}
    <div className="history-list">{history.map(entry => <div className="history-row" key={entry.id}>
      <button className="history-query" onClick={() => restore(entry)} title={entry.query}>{entry.query}</button>
      <div className="history-actions"><button className="history-action" title="Повторить поиск" aria-label={'Повторить поиск: ' + entry.query} onClick={() => rerun(entry)}>
        <svg aria-hidden="true" viewBox="0 0 24 24"><path d="M4 10a8 8 0 1 1 1.7 7M4 4v6h6"/></svg>
      </button>
      <button className="history-delete" title="Удалить из истории" aria-label={'Удалить из истории: ' + entry.query} onClick={() => {
        setHistory(entries => entries.filter(item => item.id !== entry.id));
        requestAnimationFrame(() => document.querySelector('dialog.drawer .close')?.focus());
      }}><svg aria-hidden="true" viewBox="0 0 24 24"><path d="M3 6h18M9 6V3h6v3m-10 0 1 15h12l1-15M10 10v7m4-7v7"/></svg></button></div></div>)}</div></Modal>}
  {panel === 'conditions' && <Modal title="Как я понял запрос" close={closePanel}>
    {groups.occasion?.length > 0 && <section>
      <h3>Повод просмотра</h3>
      <div className="chips">{groups.occasion.map((label, index) => <span className="chip" key={index}>{label}</span>)}</div>
    </section>}
    {intentGroups ? <>{intentGroups.map(([label, items]) => items.length > 0 && <section key={label}>
      <h3>{label}</h3><ul className="intent-conditions">{items.map((intent, i) => <li key={i}>
        <span>{intent.polarity === 'exclude' ? 'Исключить ' : ''}{String(intent.value ?? intent.source)}</span>
        <small>«{intent.source}»</small>{intent.reason && <small>{intent.reason}</small>}
      </li>)}</ul>
    </section>)}{groups.uncovered?.length > 0 && <section><h3>Требует уточнения</h3>
      <ul className="intent-conditions">{groups.uncovered.map((fragment, i) => <li key={i}>«{fragment}»</li>)}</ul>
    </section>}</> : [['Обязательно', groups.strict], ['Желательно', groups.preferences], ['Ситуация', groups.situation]].map(
      ([label, items]) => items?.length > 0 && <section key={label}><h3>{label}</h3>
        <div className="chips">{items.map((s, i) => <span className="chip" key={i}>{s}</span>)}</div>
      </section>)}
    {!intentGroups && (response?.trace?.planner || response?.trace?.occasion?.path === 'local') && <p className="parse-method">
      {response.trace.planner === 'llm' ? 'Запрос разобрала модель, условия проверены по каталогу.' :
        response.trace.planner === 'fallback' ? 'Запрос разобран правилами: модель сейчас недоступна.' :
          'Запрос разобран правилами.'}
    </p>}
  </Modal>}
  {panel?.item && <Details hit={panel} close={closePanel}/>}
  </>;
}

createRoot(document.getElementById('root')).render(<App/>);
