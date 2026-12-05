import React, { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { Card } from './Cards';
import Chat from './Chat';
import { ConditionsButton, ConditionsPanel, ConditionsRow, groupsOf } from './Conditions';
import Details from './Details';
import History from './History';
import { EdgeContours, PosterWall } from './Wall';
import { Icon, useIsPhone } from './ui';

const newId = () => Array.from(crypto.getRandomValues(new Uint8Array(8)), b => b.toString(16).padStart(2, '0')).join('');

// search(request) keeps the existing contract: { query, k, cursor, conversation_id, context } -> { hits, next_cursor, interpretation, context, message }.
const Screen = forwardRef(function Screen({ variant = 'A', posters, examples, search, answerAbout, initialHistory = [], seed }, ref) {
  const phone = useIsPhone();
  const [history, setHistory] = useState(initialHistory);
  const [snapshot, setSnapshot] = useState(null);
  const [pending, setPending] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [draft, setDraft] = useState('');
  const [panel, setPanel] = useState(null);
  const [chat, setChat] = useState(null);
  const [reply, setReply] = useState('');
  const [chatPending, setChatPending] = useState(null);
  const opener = useRef(null);
  const chatOpener = useRef(null);
  const sentinel = useRef(null);
  const token = useRef(0);
  const latest = useRef({});
  latest.current = { snapshot, loadingMore, chat };

  const response = snapshot?.response;
  const showResults = Boolean(snapshot || pending);
  const empty = response && response.hits.length === 0;
  const groups = groupsOf(response?.interpretation);

  useEffect(() => { document.body.classList.toggle('has-results', showResults); }, [showResults]);

  function openPanel(value, button) { opener.current = button; setPanel(value); }
  const closePanel = () => setPanel(null);
  const save = entry => setHistory(list => [entry, ...list.filter(e => e.id !== entry.id)].slice(0, 40));
  const update = entry => setHistory(list => list.map(e => (e.id === entry.id ? entry : e)));

  async function searchCatalog(text, inputContext = null) {
    const query = text.trim();
    if (!query) return;
    const my = ++token.current;
    setPanel(null); setChat(null); setChatPending(null); setReply(''); setPending(true); setSnapshot(null); setDraft(query);
    const conversation = newId();
    const data = await search({ query, k: 3, conversation_id: conversation, ...(inputContext ? { context: inputContext } : {}) });
    if (my !== token.current) return;
    const entry = { id: newId(), conversation, query, inputContext, response: data, discussion: [{ query, answer: data.message || '' }] };
    setPending(false); setSnapshot(entry); save(entry);
    window.scrollTo(0, 0);
  }

  async function loadMore() {
    const { snapshot: current, loadingMore: busy } = latest.current;
    if (!current?.response.next_cursor || busy) return;
    setLoadingMore(true);
    const my = token.current;
    const data = await search({ query: current.query, k: 3, cursor: current.response.next_cursor, conversation_id: current.conversation, context: current.response.context });
    setLoadingMore(false);
    if (my !== token.current) return;
    const seen = new Set(current.response.hits.map(h => h.item.uid));
    const next = { ...current, response: { ...current.response, hits: [...current.response.hits, ...data.hits.filter(h => !seen.has(h.item.uid))], next_cursor: data.next_cursor } };
    setSnapshot(next); update(next);
  }

  useEffect(() => {
    const node = sentinel.current;
    if (!node || !response?.next_cursor) return;
    const observer = new IntersectionObserver(entries => { if (entries[0].isIntersecting) loadMore(); }, { rootMargin: '240px' });
    observer.observe(node);
    return () => observer.disconnect();
  }, [response?.next_cursor, response?.hits.length, loadingMore]);

  async function submitChat(text) {
    const query = text.trim();
    const { snapshot: current, chat: about } = latest.current;
    if (!query || !current) return;
    setReply(''); setChatPending(query);
    let turn, next = current;
    if (about?.item) {
      turn = { query, answer: about.answer(query), about: about.item.uid };
    } else {
      const data = await search({ query, k: 3, conversation_id: current.conversation, context: { ...current.response.context, refine: true } });
      turn = { query, answer: data.message || '', selectionUnchanged: data.selection_unchanged === true };
      if (!data.selection_unchanged) next = { ...current, response: { ...data, context: { ...data.context, refine: false } } };
    }
    next = { ...next, discussion: [...next.discussion, turn] };
    setChatPending(null); setSnapshot(next); update(next);
  }

  function openChat(button, about = null) {
    chatOpener.current = button;
    setChat(about ? { item: about, answer: q => answerAbout(about, q) } : {});
    setReply('');
  }
  function closeChat() {
    setChat(null);
    requestAnimationFrame(() => chatOpener.current?.isConnected && chatOpener.current.focus({ preventScroll: true }));
  }

  function restore(entry) { setPanel(null); setChat(null); setPending(false); token.current++; setSnapshot(entry); setDraft(entry.query); window.scrollTo(0, 0); }
  function rerun(entry) { searchCatalog(entry.query, entry.inputContext); }
  const remove = id => setHistory(list => list.filter(e => e.id !== id));

  useImperativeHandle(ref, () => ({
    search: searchCatalog,
    history: () => setPanel('history'),
    details: (index = 0) => setPanel({ hit: latest.current.snapshot.response.hits[index] }),
    chat: () => setChat({}),
    refine: text => { setChat({}); return submitChat(text); },
  }));

  const topic = chat?.item;
  const turns = chat ? (snapshot?.discussion || []).filter(t => t.answer && (topic ? t.about === topic.uid : !t.about)) : [];
  const chatTitle = topic ? topic.title : '«' + (snapshot?.query || '') + '»';
  const chatOptions = topic ? ['Сколько идёт?', 'Чем отличается от остальных?'] : ['только до полутора часов', 'что-нибудь свежее'];
  const hits = response?.hits || [];
  const chatReady = Boolean(response) && !empty;

  return <div className={'app variant-' + variant + (showResults ? ' is-results' : ' is-landing')}>
    {showResults ? <EdgeContours/> : <PosterWall posters={posters} seed={seed} phone={phone}/>}
    <header className="bar"><div className="bar-in">
      <button className="brand" onClick={() => { token.current++; setSnapshot(null); setPending(false); setChat(null); setDraft(''); }} aria-label="Сеанс, на главную">
        <span className="logo"><Icon.play/></span><b>Сеанс</b></button>
      <form className="search" role="search" onSubmit={e => { e.preventDefault(); searchCatalog(draft); }}>
        <Icon.search/>
        <label className="sr" htmlFor="q">Поиск по всему каталогу</label>
        <input id="q" value={draft} onChange={e => setDraft(e.target.value)} maxLength={500} autoComplete="off" enterKeyHint="search" placeholder="Поиск по всему каталогу"/>
        <button className="go" disabled={!draft.trim()}>Найти</button></form>
      <button className="pill history-btn" onClick={e => openPanel('history', e.currentTarget)} aria-haspopup="dialog" aria-label="История"><Icon.history/><span className="label">История</span></button>
    </div></header>

    {!showResults && <main className="landing">
      <h1>Опишите, что хочется посмотреть</h1>
      <ul className="examples">{examples.map(q => <li key={q}><button className="example" title={q} onClick={() => { setDraft(q); document.getElementById('q')?.focus(); }}>{q}</button></li>)}</ul>
    </main>}

    {showResults && <div className={'workspace' + (chat && chatReady ? ' with-chat' : '')}>
      <main className="results">
        {pending && <div role="status" className="loading"><span className="spin"/>Ищу по каталогу Иви</div>}
        {pending && <div className="cards skeleton" aria-hidden="true"><i/><i/><i/></div>}
        {snapshot && <>
          <div className="collection-head">
            <h1>{snapshot.query}</h1>
            <div className="head-actions">
              {variant === 'A' && !empty && <ConditionsButton interpretation={response.interpretation} onOpen={button => openPanel('conditions', button)}/>}
              {chatReady && <button className="pill" aria-controls="chat" aria-expanded={Boolean(chat)} onClick={e => (chat ? closeChat() : openChat(e.currentTarget))}><Icon.chat/>Обсудить подборку</button>}
            </div>
            {variant === 'B' && !empty && <ConditionsRow key={snapshot.id + groups.total} interpretation={response.interpretation}/>}
          </div>
          {empty ? <section className="empty"><h2>Ничего не нашлось</h2><p>{response.message}</p>
            <button className="btn" onClick={() => { setDraft(''); document.getElementById('q')?.focus(); }}>Изменить запрос</button></section>
            : <>
              <div className="cards">{hits.map((hit, i) => <Card key={hit.item.uid} hit={hit} lead={i === 0}
                onOpen={(h, button) => openPanel({ hit: h }, button)}
                onDiscuss={(h, button) => openChat(button, h.item)}/>)}</div>
              <div ref={sentinel} className="sentinel">{loadingMore ? <div role="status" className="loading"><span className="spin"/>Подгружаю ещё</div> : <span className="sr" role="status">{'Показано вариантов: ' + hits.length}</span>}</div>
            </>}
        </>}
      </main>
      {chat && chatReady && <Chat title={chatTitle} turns={turns} pending={chatPending} options={chatOptions} onSubmit={submitChat} onClose={closeChat} value={reply} onChange={setReply}/>}
    </div>}

    {panel === 'history' && <History entries={history} onRestore={restore} onRerun={rerun} onDelete={remove} onClose={closePanel} opener={opener.current}/>}
    {panel === 'conditions' && <ConditionsPanel interpretation={response.interpretation} onClose={closePanel} opener={opener.current}/>}
    {panel?.hit && <Details hit={panel.hit} onClose={closePanel} opener={opener.current}/>}
  </div>;
});

export default Screen;
