import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Details, LeadBanner, Modal } from './Cards';
import { ArcGraph } from './Evidence';
import { Landing, ResponseNotes, ResultHeader } from './Afisha';
import { GridProbe, PosterGrid, useGridLayout } from './Grid';
import { conditions, fetchSearch, filterChips, readHistory, writeHistory } from './search';
import Discussion, { answerText, BotIcon, discussionFor } from './Discussion';
import './style.css';

const chatThemeKey = 'seans.chat-theme';

function readChatTheme() {
  try { return localStorage.getItem(chatThemeKey) === 'light' ? 'light' : 'dark'; }
  catch { return 'dark'; }
}

function newId() {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
}

function validSnapshot(value) { return typeof value === 'string' && /^[0-9a-f]{64}$/.test(value); }

function App() {
  const [history, setHistory] = useState(readHistory);
  const [snapshot, setSnapshot] = useState(null);
  const [pending, setPending] = useState(null);
  const [error, setError] = useState(null);
  const [chatOpen, setChatOpen] = useState(false);
  const [chatTheme, setChatTheme] = useState(readChatTheme);
  const [reply, setReply] = useState('');
  const chatTrigger = useRef(null);
  const [panel, setPanel] = useState(null);
  const controller = useRef(null);
  function openPanel(value, button) {
    button?.focus({ preventScroll: true });
    setChatOpen(false);
    setPanel(value);
  }
  function closePanel() {
    setPanel(null);
  }
  const moreTarget = useRef(null);
  const pageEnd = useRef(null);
  const restored = useRef(false);
  const layout = useGridLayout();
  const chatModal = chatOpen && matchMedia('(max-width: 760px)').matches;
  const response = snapshot?.response;
  const showResults = Boolean(snapshot || pending || error);
  const groups = conditions(response);
  const chips = filterChips(groups);
  const activeIntents = groups.intents;
  const intentGroups = activeIntents && [
    ['Обязательно', activeIntents.filter(intent => intent.strength === 'must' && !['situation', 'other_requirement'].includes(intent.kind))],
    ['Желательно', activeIntents.filter(intent => intent.strength === 'prefer' && !['situation', 'other_requirement'].includes(intent.kind))],
    ['Ситуация', activeIntents.filter(intent => intent.kind === 'situation')],
    ['Не могу проверить', activeIntents.filter(intent => intent.kind === 'other_requirement')],
    ['Снятые условия', groups.intents_removed || []],
  ];

  useEffect(() => { writeHistory(history); }, [history]);
  useEffect(() => {
    try { localStorage.setItem(chatThemeKey, chatTheme); }
    catch { /* The selected theme remains available for this visit. */ }
  }, [chatTheme]);
  useEffect(() => () => controller.current?.abort(), []);
  useLayoutEffect(() => {
    if (moreTarget.current != null) {
      document.querySelectorAll('.movie-result')[moreTarget.current]?.focus();
      moreTarget.current = null;
    }
  }, [snapshot]);

  useEffect(() => {
    const target = pageEnd.current;
    if (!target || !response?.next_cursor || !response.hits.length || pending || error || panel || chatModal ||
        !window.IntersectionObserver) return;
    let active = true;
    const observer = new IntersectionObserver(entries => {
      if (!active || !target.isConnected || document.querySelector('dialog[open]')) return;
      if (entries.some(entry => entry.isIntersecting) && !restored.current && !target.contains(document.activeElement)) {
        nextPage(false);
      }
    }, { rootMargin: `0px 0px ${layout.margin}px 0px` });
    observer.observe(target);
    function resume(event) {
      if (event.target.closest?.('#discussion, dialog') || !restored.current || (event.type === 'scroll' && window.scrollY <= 0) || (event.type === 'wheel' && event.deltaY <= 0)) return;
      restored.current = false;
      observer.unobserve(target);
      observer.observe(target);
    }
    const events = restored.current ? ['wheel', 'touchmove', 'scroll', 'resize'] : [];
    for (const event of events) window.addEventListener(event, resume, { passive: true });
    return () => {
      active = false;
      observer.disconnect();
      for (const event of events) window.removeEventListener(event, resume);
    };
  }, [snapshot, pending, error, panel, chatModal, layout.margin, layout.next]);

  function reset() {
    moreTarget.current = null;
    restored.current = false;
    controller.current?.abort();
    controller.current = null;
    setPending(null); setError(null); setPanel(null); setChatOpen(false); setReply('');
  }

  function home() {
    reset(); setSnapshot(null);
    requestAnimationFrame(() => document.getElementById('catalogQuery')?.focus({ preventScroll: true }));
  }

  function removeHistoryEntry(id, button) {
    const row = button.closest('.history-row');
    const neighbor = row.nextElementSibling || row.previousElementSibling;
    const target = neighbor?.querySelector('.history-query') || row.closest('dialog').querySelector('.sheet-label');
    target?.focus({ preventScroll: true });
    setHistory(entries => entries.filter(entry => entry.id !== id));
  }

  async function run(request, base = null, focusNew = false, previousTurns = []) {
    controller.current?.abort();
    const active = new AbortController();
    controller.current = active;
    setPending(request); setError(null);
    const selectedUid = request.context?.selected_uid;
    if (!selectedUid) setPanel(null);
    try {
      const data = await fetchSearch(request, active.signal);
      if (active.signal.aborted) return;
      let next;
      const keepsSelection = data.selection_unchanged === true && request.context?.refine && snapshot?.conversation === request.conversation_id;
      if (keepsSelection) {
        const item = selectedUid && snapshot.response.hits.find(hit => hit.item.uid === selectedUid)?.item;
        const scope = item ? { uid: item.uid, title: item.title, kind: item.kind } : undefined;
        next = { ...snapshot, discussion: [...previousTurns, { query: request.query, answer: data.message,
          sources: data.assistant_sources, mode: data.assistant_mode, selectionUnchanged: true, scope }] };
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
        restored.current = false;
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
    run({ query, k: layout.first, conversation_id: newId() });
    window.scrollTo(0, 0);
  }

  function refine(text, item) {
    const query = text.trim();
    if (!query || !snapshot?.response.context || (pending && !pending.cursor)) return;
    const context = { ...snapshot.response.context, refine: true };
    if (item) context.selected_uid = item.uid;
    else {
      delete context.selected_uid;
      setReply('');
      setChatOpen(true);
    }
    run({ query, k: layout.first, conversation_id: snapshot.conversation, context },
      null, false, discussionFor(snapshot));
  }

  function closeChat() {
    setChatOpen(false);
    requestAnimationFrame(() => chatTrigger.current?.focus({ preventScroll: true }));
  }

  function nextPage(focusNew) {
    if (controller.current || !response?.next_cursor) return;
    restored.current = false;
    const request = { query: snapshot.query, k: layout.next, conversation_id: snapshot.conversation, cursor: response.next_cursor };
    if (validSnapshot(response.snapshot_id)) request.snapshot_id = response.snapshot_id;
    if (response.context != null) request.context = response.context;
    run(request, snapshot, focusNew);
  }

  function rerun(entry) {
    const request = { query: entry.query, k: layout.first, conversation_id: newId() };
    if (entry.inputContext != null) {
      request.context = { ...entry.inputContext };
      delete request.context.snapshot_id;
      delete request.context.selected_uid;
    }
    reset(); setSnapshot(null);
    const turns = discussionFor(entry);
    const selectionTurn = turns.findLastIndex(turn => !turn.selectionUnchanged);
    run(request, null, false, turns.slice(0, selectionTurn));
    window.scrollTo(0, 0);
  }

  function restore(entry) { reset(); restored.current = true; setSnapshot(entry); window.scrollTo(0, 0); }
  const pageBusy = pending?.cursor != null;
  const chatBusy = !pageBusy && pending?.context?.refine && snapshot?.conversation === pending.conversation_id ? pending : null;
  const chatFailure = error && !error.base && snapshot?.conversation === error.request.conversation_id && error.request.context?.refine ? error : null;
  const showSnapshot = snapshot && (!pending || pageBusy || chatBusy) && (!error || error.base || chatFailure);
  const canChat = Boolean(showSnapshot && response?.context);
  const chatLabel = response?.clarification && !response.clarification.options?.length ? 'Уточнить запрос' : 'Обсудить подборку';
  const collectionTitle = snapshot && discussionFor(snapshot)[0]?.query;
  const retry = () => {
    if (error.expired && snapshot) rerun(snapshot);
    else run(error.request, error.base, false, error.previousTurns);
  };
  const chat = canChat && { snapshot, pending: chatBusy, failure: chatFailure, submit: refine, retry, value: reply, change: setReply, theme: chatTheme };
  const openHistory = e => openPanel('history', e.currentTarget);
  const hits = showSnapshot ? response.hits : [];
  const header = <ResultHeader response={showSnapshot ? response : null} title={showSnapshot ? collectionTitle : pending?.query || error?.request.query}
    lastQuery={showSnapshot ? snapshot.query : null} chips={chips} history={openHistory} home={home} search={searchCatalog}
    openConditions={e => openPanel('conditions', e.currentTarget)} chatTheme={chatTheme}
    toggleChatTheme={() => setChatTheme(theme => theme === 'dark' ? 'light' : 'dark')}/>;

  return <>
    <GridProbe probe={layout.probe}/>
    {!showResults ? <Landing search={searchCatalog} history={openHistory}/> : <main className="afisha">
      <LeadBanner hit={hits[0]} selectionId={snapshot?.id} header={header} open={openPanel}/>
      {pending && !pageBusy && !chatBusy && <section className="loading edge" role="status">
        <p>Ищем в каталоге Иви</p><div className="skeleton-grid" aria-hidden="true"><i/><i/><i/></div>
      </section>}
      {error && !error.base && (!chatFailure || (!chatOpen && !panel?.item)) && <section className="state-box" role="alert">
        <h2>Не удалось выполнить поиск</h2><p>{error.request.query}</p><button className="btn" onClick={retry}>Повторить</button>
      </section>}
      {showSnapshot && <>
        <ResponseNotes response={response} refine={refine} chatOpen={chatOpen} openChat={() => setChatOpen(true)}/>
        {hits.length > 1 && <PosterGrid key={snapshot.id} hits={hits.slice(1)} open={openPanel} eagerCount={layout.eager}/>}
        {(hits.length > 0 || response.next_cursor || error?.base) && <footer className="pagination">
          <p role="status">{pageBusy ? 'Загружаем ещё варианты…' : (response.total != null
            ? `Показано ${hits.length} из ${response.total}` : `Показано вариантов: ${hits.length}`)}</p>
          {error?.base ? <div role="alert">
            <h2>{error.expired ? 'Страница подборки устарела' : 'Не удалось загрузить ещё варианты'}</h2>
            <button className="btn" onClick={() => error.expired ? rerun(error.base) : run(error.request, error.base, true)}>
              {error.expired ? 'Рассчитать подборку заново' : 'Повторить'}
            </button>
          </div> : response.next_cursor != null && <div ref={pageEnd}><button className="btn more-results" aria-disabled={pageBusy} onClick={() => nextPage(true)}>Показать ещё</button></div>}
        </footer>}
        {canChat && <button className="discuss" type="button" ref={chatTrigger} aria-controls="discussion" aria-expanded={chatOpen}
          aria-label={chatLabel} title={chatLabel} onClick={() => setChatOpen(true)}><BotIcon/></button>}
      </>}
    </main>}
    {chat && chatOpen && !panel && <Discussion {...chat} close={closeChat}/>}
  {panel === 'history' && <Modal title="История поисков" drawer close={closePanel}>
    {!history.length && <p className="history-empty">Здесь появятся ваши подборки. Начните поиск, чтобы сохранить результат.</p>}
    <div className="history-list">{history.map(entry => <div className="history-row" key={entry.id}>
      <button className="history-query" onClick={() => restore(entry)} title={entry.query}>{entry.query}</button>
      <div className="history-actions"><button className="history-action" title="Повторить поиск" aria-label={'Повторить поиск: ' + entry.query} onClick={() => rerun(entry)}>
        <svg aria-hidden="true" viewBox="0 0 24 24"><path d="M4 10a8 8 0 1 1 1.7 7M4 4v6h6"/></svg>
      </button>
      <button className="history-delete" title="Удалить из истории" aria-label={'Удалить из истории: ' + entry.query}
        onClick={e => removeHistoryEntry(entry.id, e.currentTarget)}><svg aria-hidden="true" viewBox="0 0 24 24"><path d="M3 6h18M9 6V3h6v3m-10 0 1 15h12l1-15M10 10v7m4-7v7"/></svg></button></div></div>)}</div></Modal>}
  {panel === 'conditions' && <Modal title="Как я понял запрос" close={closePanel}>
    <p className="conditions-query">«{collectionTitle}»</p>
    {groups.occasion?.length > 0 && <section><h3>Повод просмотра</h3>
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
        response.trace.planner === 'fallback' ? 'Модель сейчас недоступна. Запрос разобран правилами.' : 'Запрос разобран правилами.'}
    </p>}
  </Modal>}
  {panel?.item && <Details key={panel.item.uid} hit={panel} chat={chat} close={closePanel}/>}
  {panel?.storyArc && <Modal title="Форма сюжета" className="story-sheet" close={closePanel}>
    <ArcGraph arc={panel.storyArc} title={panel.title}/>
  </Modal>}
  </>;
}

createRoot(document.getElementById('root')).render(<App/>);
