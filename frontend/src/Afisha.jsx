import React, { useRef, useState } from 'react';

const examples = [
  'Французский боевик про угнанный истребитель',
  'Французские комедии после 2020 года',
  'Боевики с Бенуа Мажимелем',
  'Что-то уютное на вечер',
];

function Magnifier() {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
    <circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4.5 4.5"/>
  </svg>;
}

export function ArrowIcon() {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.3" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M5 12h14m-6-6 6 6-6 6"/>
  </svg>;
}

function SearchBox({ compact = false, submit }) {
  const [value, setValue] = useState('');
  const [expanded, setExpanded] = useState(false);
  const input = useRef(null);
  function collapse() {
    input.current?.focus({ preventScroll: true });
    setExpanded(false);
  }
  return <form className={'catalog-search' + (compact ? ' compact-search' : '')} role="search"
    data-expanded={expanded || undefined} onBlur={e => {
      if (!e.currentTarget.contains(e.relatedTarget)) setExpanded(false);
    }} onSubmit={e => {
      e.preventDefault();
      if (!value.trim()) return;
      submit(value.trim());
      setValue('');
      if (compact) collapse();
    }}>
    {compact && <label className="search-icon" htmlFor="catalogQuery"><Magnifier/></label>}
    <label className="sr" htmlFor="catalogQuery">Поиск по всему каталогу</label>
    <input ref={input} id="catalogQuery" type="text" autoComplete="off" maxLength={500}
      placeholder={compact ? (expanded ? 'Опишите, что хотите посмотреть' : 'Новый поиск') : 'Что хотите посмотреть?'}
      value={value} onChange={e => { setValue(e.target.value); setExpanded(true); }} onFocus={() => setExpanded(true)}
      onClick={() => setExpanded(true)} enterKeyHint="search"
      onKeyDown={e => {
        if (e.key === 'Escape' && compact) { e.preventDefault(); collapse(); }
        if (e.key === 'Enter' && (e.nativeEvent.isComposing || e.keyCode === 229)) e.preventDefault();
      }}/>
    {compact && expanded && <button className="search-close" type="button" aria-label="Свернуть новый поиск" onClick={collapse}>×</button>}
    {(!compact || expanded) && <button className="search-go" type="submit" disabled={!value.trim()} aria-label="Искать">
      {compact ? <ArrowIcon/> : 'Искать'}
    </button>}
  </form>;
}

function HistoryButton({ open }) {
  return <button type="button" className="history-trigger" aria-label="История поисков" title="История поисков" onClick={open}>
    <svg viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.7" fill="none" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M3.3 11a8.6 8.6 0 1 1 1.8 6.4M3 4v6h6M12 7v5l3 2"/>
    </svg>
  </button>;
}

function ChatThemeButton({ theme, toggle }) {
  const light = theme === 'light';
  return <button type="button" className="chat-theme-trigger" aria-label="Светлая тема чата" aria-pressed={light}
    title={light ? 'Включить тёмную тему чата' : 'Включить светлую тему чата'} onClick={toggle}>
    <svg viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.7" fill="none" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {light ? <path d="M20.7 14.2A8.8 8.8 0 0 1 9.8 3.3a8.8 8.8 0 1 0 10.9 10.9Z"/> :
        <><circle cx="12" cy="12" r="4"/><path d="M12 2.5v2m0 15v2m9.5-9.5h-2m-15 0h-2m16.2-6.7-1.4 1.4m-10.6 10.6-1.4 1.4m13.4 0-1.4-1.4M6.7 6.7 5.3 5.3"/></>}
    </svg>
  </button>;
}

export function Landing({ search, history }) {
  return <main className="landing">
    <div className="landing-tools"><HistoryButton open={history}/></div>
    <div className="landing-in">
      <h1>Что хочется посмотреть?</h1>
      <SearchBox submit={search}/>
      <div className="examples" aria-label="Примеры запросов">{examples.map(query =>
        <button key={query} type="button" onClick={() => search(query)}>{query}</button>
      )}</div>
    </div>
  </main>;
}

function variants(count) {
  const tens = count % 100;
  const ones = count % 10;
  if (tens >= 11 && tens <= 14) return 'вариантов';
  if (ones === 1) return 'вариант';
  return ones >= 2 && ones <= 4 ? 'варианта' : 'вариантов';
}

export function ResultHeader({ response, title, lastQuery, chips, openConditions, history, home, search, chatTheme, toggleChatTheme }) {
  const total = response?.total ?? (response && !response.next_cursor ? response.hits.length : null);
  const hasCards = Boolean(response?.hits.length);
  const heading = hasCards && total != null ? `Нашёл ${total} ${variants(total)}` : title || 'Поиск по каталогу';
  return <header className="result-header">
    <div className="result-tools edge">
      <h1>{heading}</h1>
      <SearchBox compact submit={search}/>
      <div className="result-shortcuts">
        <ChatThemeButton theme={chatTheme} toggle={toggleChatTheme}/>
        <HistoryButton open={history}/>
        <button className="home-trigger" type="button" onClick={home} aria-label="Сеанс — на главную" title="На главную">
          <svg viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.7" fill="none" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="m3 10 9-7 9 7M5 9v11h5v-6h4v6h5V9"/>
          </svg>
        </button>
      </div>
    </div>
    {response && <div className="condition-row edge">
      {chips.length > 0 && <ul aria-label="Условия поиска">{chips.map(label => <li key={label}>{label}</li>)}</ul>}
      <button type="button" className="conditions-link" onClick={openConditions}>О запросе</button>
    </div>}
    {lastQuery && lastQuery !== title && <p className="last-query edge">Уточнение · {lastQuery}</p>}
  </header>;
}

export function ResponseNotes({ response, refine, openChat, chatOpen }) {
  const clarification = response.clarification;
  const empty = response.status === 'no_results' || (!response.status && response.empty);
  const message = response.message;
  const showMessage = message && !empty && !clarification && message !== `В подборке: ${response.total}`;
  return <>
    {empty && !clarification && <section className="state-box" role="status">
      <h2>{message || 'В текущей подборке ничего не нашли'}</h2>
      {response.trace?.why_empty === 'no_supported_match' && <p>Попробуйте добавить деталь сцены, актёра или год.</p>}
    </section>}
    {showMessage && <p className="result-note edge" role="status">{message}</p>}
    {response.warnings?.map((warning, i) => <p key={i} className="warning edge">{warning}</p>)}
    {clarification && !chatOpen && <section className="state-box" role="status">
      <h2>{clarification.question}</h2>
      <div className="chips">{clarification.options?.map(option => <button key={option} className="btn" onClick={() => refine(option)}>{option}</button>)}
        <button className="btn" onClick={openChat}>Ответить своими словами</button>
      </div>
    </section>}
    {response.suggestions?.length > 0 && !clarification && <div className="chips suggestions edge" role="group" aria-label="Уточнить подборку">
      {response.suggestions.map(option => <button key={option.query} className="btn" onClick={() => refine(option.query)}>{option.label}</button>)}
    </div>}
  </>;
}
