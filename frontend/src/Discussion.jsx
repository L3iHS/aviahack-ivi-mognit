import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { safeUrl } from './search';
import { ArrowIcon } from './Afisha';
import './discussion-theme.css';

export function answerText(response) {
  return response?.message || response?.clarification?.question ||
    (response?.status === 'no_results' ? 'В текущей подборке ничего не нашли' : '');
}

export function discussionFor(entry) {
  if (entry?.discussion) return entry.discussion;
  const turns = entry?.response?.context?.turns || [];
  const queries = [...turns.slice(0, -1), entry.query];
  return queries.map((query, i) => ({ query, answer: i === queries.length - 1 ? answerText(entry.response) : '' }));
}

export function aboutItem(item) {
  return { movie: 'о фильме', series: 'о сериале' }[item.kind] || 'о карточке';
}

export function BotIcon() {
  return <span className="assistant-symbol" aria-hidden="true">
    <span className="assistant-face"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
      <rect x="4.5" y="8" width="15" height="11" rx="4"/><path d="M12 8V5"/><circle cx="12" cy="4" r=".8" fill="currentColor"/>
      <g className="bot-eyes" fill="currentColor" stroke="none"><circle cx="9" cy="13.5" r="1"/><circle cx="15" cy="13.5" r="1"/></g>
    </svg></span>
    <span className="assistant-arrow"><ArrowIcon/></span>
  </span>;
}

export default function Discussion({ snapshot, scope, pending, failure, submit, retry, close, value, change, theme = 'dark' }) {
  const [phone, setPhone] = useState(() => matchMedia('(max-width: 760px)').matches);
  const surface = useRef(null);
  const input = useRef(null);
  const log = useRef(null);
  const response = snapshot.response;
  const turns = discussionFor(snapshot);
  const visible = scope ? turns.filter(turn => turn.scope?.uid === scope.uid) : turns;
  const waiting = pending && (!scope || pending.context?.selected_uid === scope.uid) ? pending : null;
  const error = failure && (!scope || failure.request.context?.selected_uid === scope.uid) ? failure : null;
  const options = scope ? [] : response.clarification?.options?.map(query => ({ label: query, query })) || response.suggestions || [];
  const modal = phone && !scope;
  useEffect(() => {
    const media = matchMedia('(max-width: 760px)');
    const sync = () => setPhone(media.matches);
    media.addEventListener('change', sync);
    return () => media.removeEventListener('change', sync);
  }, []);
  useLayoutEffect(() => {
    const dialog = surface.current;
    if (modal) dialog.showModal();
    input.current?.focus({ preventScroll: true });
    return () => { if (modal) dialog.close(); };
  }, [modal, scope?.uid]);
  useEffect(() => { if (log.current) log.current.scrollTop = log.current.scrollHeight; }, [snapshot.discussion, pending, failure]);
  function send(query) {
    if (pending || !query.trim()) return;
    input.current?.focus({ preventScroll: true });
    submit(query);
  }
  const hasMessages = visible.length > 0 || waiting || error;
  const thread = (!scope || hasMessages) && <div className="thread-panel">
      {!scope && <header className="talk-head"><div><h2>Чат с агентом</h2><p>О подборке «{turns[0]?.query}»</p></div>
        <button type="button" className="close" aria-label="Закрыть чат" onClick={close}>×</button></header>}
      {hasMessages && <div className="talk-log" ref={log} role="log" aria-label={scope ? 'Обсуждение «' + scope.title + '»' : 'Обсуждение подборки'} aria-live="polite">
        {visible.map((turn, i) => <React.Fragment key={i}>
          <div className="talk-user">{turn.scope && !scope && <small>Вопрос {aboutItem(turn.scope)} «{turn.scope.title}»</small>}<span className="sr">Вы. </span>{turn.query}</div>
          {turn.answer && <div className="talk-answer"><b>Сеанс</b><p>{turn.answer}</p>
            {turn.mode === 'fallback' && <small className="talk-mode">Ответ по данным каталога</small>}
            {Array.isArray(turn.sources) && <div className="talk-sources">{turn.sources.map((source, j) => {
              const href = safeUrl(source?.url);
              return href && <a key={j} href={href} target="_blank" rel="noreferrer">{source.title || 'Источник'} ↗</a>;
            })}</div>}
          </div>}
        </React.Fragment>)}
        {(waiting || error) && <p className="talk-user">{(waiting || error.request).query}</p>}
        {waiting && <p role="status">Ищем ответ…</p>}
        {error && <div role="alert">{error.expired ? 'Сохранённая подборка устарела.' : 'Не удалось получить ответ.'}
          {' '}<button className="btn" onClick={retry}>{error.expired ? 'Рассчитать подборку заново' : 'Повторить'}</button>
        </div>}
      </div>}
      {!waiting && !error && options.length > 0 && <div className="talk-options">{options.map(option =>
        <button key={option.query} onClick={() => send(option.query)}>{option.label}</button>
      )}</div>}
    </div>;
  const form = <form className="talk-form" onSubmit={e => { e.preventDefault(); send(value); }}>
      <div className="talk-field-window"><div className="talk-field">
        {scope && <button type="button" className="film-chat-close" aria-label="Закрыть чат" onClick={close}>×</button>}
        <label className="sr" htmlFor={scope ? 'filmReply' : 'agentReply'}>{scope ? 'Спросить ' + aboutItem(scope) : 'Уточнить эту подборку'}</label>
        <input ref={input} id={scope ? 'filmReply' : 'agentReply'} value={value} maxLength={500} autoComplete="off" enterKeyHint="send"
          placeholder={scope ? 'Спросите про «' + scope.title + '»' : 'Спросите о подборке…'} onChange={e => change(e.target.value)}
          onKeyDown={e => { if (e.key === 'Enter' && (e.nativeEvent.isComposing || e.keyCode === 229)) e.preventDefault(); }}/>
      </div></div>
      <button type="submit" className="talk-send" aria-label="Отправить агенту" disabled={Boolean(pending) || !value.trim()}><BotIcon/></button>
    </form>;
  const content = <>{thread}{form}</>;
  const common = {
    id: scope ? 'film-discussion' : 'discussion', ref: surface,
    className: 'discussion' + (scope ? ' film-discussion' : ''),
    'data-theme': theme,
    'aria-label': scope ? 'Помощник ' + aboutItem(scope) + ' «' + scope.title + '»' : 'Чат с агентом',
    onKeyDown: e => {
      if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); }
    },
  };
  return modal ? <dialog {...common} onCancel={e => { e.preventDefault(); close(); }} onClick={e => {
    if (e.target !== surface.current) return;
    const rect = surface.current.getBoundingClientRect();
    if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) close();
  }}>{content}</dialog> : <aside {...common}>{content}</aside>;
}
