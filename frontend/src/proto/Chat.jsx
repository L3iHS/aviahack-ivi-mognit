import React, { useEffect, useLayoutEffect, useRef } from 'react';
import { Icon, useIsPhone } from './ui';

export default function Chat({ title, turns, pending, options, onSubmit, onClose, value, onChange }) {
  const phone = useIsPhone();
  const surface = useRef(null);
  const input = useRef(null);
  const log = useRef(null);
  useLayoutEffect(() => {
    const dialog = surface.current;
    if (phone) { dialog.showModal(); document.body.classList.add('lock'); }
    input.current?.focus({ preventScroll: true });
    return () => { if (phone) { dialog.close(); document.body.classList.remove('lock'); } };
  }, [phone]);
  useEffect(() => { if (log.current) log.current.scrollTop = log.current.scrollHeight; }, [turns, pending]);

  const content = <>
    <div className="chat-head"><div><h2>Обсудить</h2><p className="muted">{title}</p></div>
      <button className="icon-btn close" data-tip="Закрыть чат" aria-label="Закрыть чат" onClick={onClose}><Icon.close/></button></div>
    <div className="chat-log" ref={log} role="log" aria-label="Разговор о подборке" aria-live="polite">
      {turns.length === 0 && <p className="muted">Спросите про эти карточки или уточните подборку, например «только до полутора часов».</p>}
      {turns.map((t, i) => <React.Fragment key={i}><p className="msg user"><span className="sr">Вы: </span>{t.query}</p>
        {t.answer && <p className="msg bot"><span className="sr">Сеанс: </span>{t.answer}</p>}</React.Fragment>)}
      {pending && <><p className="msg user">{pending}</p><p className="msg bot" role="status"><span className="dots" aria-hidden="true"/>Обновляю подборку…</p></>}
    </div>
    <div className="chat-foot">
      {!pending && options.length > 0 && <div className="chat-options">{options.map(o => <button key={o} onClick={() => onSubmit(o)}>{o}</button>)}</div>}
      <form className="chat-form" onSubmit={e => { e.preventDefault(); if (value.trim() && !pending) onSubmit(value); }}>
        <label className="sr" htmlFor="chatInput">Сообщение</label>
        <input ref={input} id="chatInput" value={value} maxLength={500} autoComplete="off" enterKeyHint="send" placeholder="Уточнить или спросить…"
          onChange={e => onChange(e.target.value)}
          onKeyDown={e => { if (e.key === 'Escape') onClose(); }}/>
        <button className="send" aria-label="Отправить" disabled={Boolean(pending) || !value.trim()}><Icon.send/></button>
      </form></div></>;

  const common = { id: 'chat', ref: surface, className: 'chat', 'aria-label': 'Разговор о подборке' };
  return phone
    ? <dialog {...common} onCancel={e => { e.preventDefault(); onClose(); }}>{content}</dialog>
    : <aside {...common} onKeyDown={e => { if (e.key === 'Escape') onClose(); }}>{content}</aside>;
}
