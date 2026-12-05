import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { safeUrl } from './search';

export function answerText(response) {
  return response?.clarification?.question || response?.message ||
    (response?.status === 'no_results' ? 'В текущей подборке ничего не нашли' : '');
}

export function discussionFor(entry) {
  if (entry?.discussion) return entry.discussion;
  const turns = entry?.response?.context?.turns || [];
  const queries = [...turns.slice(0, -1), entry.query];
  return queries.map((query, i) => ({ query, answer: i === queries.length - 1 ? answerText(entry.response) : '' }));
}

export function ChatIcon() {
  return <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true"><path d="M5 18.5V22l4.8-3.5H18a3 3 0 0 0 3-3v-10a3 3 0 0 0-3-3H6a3 3 0 0 0-3 3v10a3 3 0 0 0 2 3Z"/><path d="M7.5 8h9m-9 4.5h6"/></svg>;
}

export default function Discussion({ snapshot, pending, failure, submit, retry, close, value, change }) {
  const [phone, setPhone] = useState(() => matchMedia('(max-width: 760px)').matches);
  const surface = useRef(null);
  const input = useRef(null);
  const log = useRef(null);
  const turns = discussionFor(snapshot);
  const response = snapshot.response;
  const options = response.clarification?.options?.map(query => ({ label: query, query })) || response.suggestions || [];
  useEffect(() => {
    const media = matchMedia('(max-width: 760px)');
    const sync = () => setPhone(media.matches);
    media.addEventListener('change', sync);
    return () => media.removeEventListener('change', sync);
  }, []);
  useLayoutEffect(() => {
    const dialog = surface.current;
    if (phone) {
      dialog.showModal();
      document.body.classList.add('lock');
    }
    input.current?.focus({ preventScroll: true });
    return () => { if (phone) { dialog.close(); document.body.classList.remove('lock'); } };
  }, [phone]);
  useEffect(() => { if (log.current) log.current.scrollTop = log.current.scrollHeight; }, [snapshot.discussion, pending, failure]);
  const content = <>
    <div className="talk-head"><div className="talk-mark"><ChatIcon/></div><div><h2>Чат с агентом</h2><p>О подборке «{turns[0]?.query}»</p></div>
      <button className="close" aria-label="Закрыть чат" onClick={close}>×</button></div>
    <div className="talk-log" ref={log} role="log" aria-label="Обсуждение подборки" aria-live="polite">
      {turns.map((turn, i) => <React.Fragment key={i}><p className="talk-user"><span className="sr">Вы. </span>{turn.query}</p>
        {turn.answer && <div className="talk-answer"><b>Сеанс</b><p>{turn.answer}</p>
          {turn.mode === 'fallback' && <small className="talk-mode">Ответ по данным каталога</small>}
          {Array.isArray(turn.sources) && turn.sources.length > 0 && <div className="talk-sources" aria-label="Источники ответа">{turn.sources.map((source, j) => {
            if (!source) return null;
            const href = safeUrl(source.url);
            return href && <a key={j} href={href} target="_blank" rel="noreferrer">{source.title || 'Источник'} ↗</a>;
          })}</div>}
        </div>}</React.Fragment>)}
      {(pending || failure) && <p className="talk-user">{(pending || failure.request).query}</p>}
      {pending && <p role="status">Ищем ответ…</p>}
      {failure && <div role="alert">Не удалось получить ответ. <button className="history-action" onClick={retry}>Повторить</button></div>}
    </div>
    <div className="talk-foot">
      {!pending && !failure && options.length > 0 && <div className="talk-options">{options.map(option => <button key={option.query} onClick={() => submit(option.query)}>{option.label}</button>)}</div>}
      <form className="talk-form" onSubmit={e => { e.preventDefault(); submit(value); }}>
        <label className="sr" htmlFor="agentReply">Уточнить эту подборку</label>
        <input ref={input} id="agentReply" value={value} maxLength={500} autoComplete="off" enterKeyHint="send" placeholder="Спросите о подборке…" onChange={e => change(e.target.value)}/>
        <button aria-label="Отправить агенту" disabled={Boolean(pending) || !value.trim()}>↑</button>
      </form>
    </div>
  </>;
  const common = { id: 'discussion', ref: surface, className: 'discussion', 'aria-label': 'Чат с агентом' };
  return phone ? <dialog {...common} onCancel={e => { e.preventDefault(); close(); }} onClick={e => {
    if (e.target === surface.current && e.clientY < surface.current.getBoundingClientRect().top) close();
  }}>{content}</dialog> : <aside {...common} onKeyDown={e => { if (e.key === 'Escape') close(); }}>{content}</aside>;
}
