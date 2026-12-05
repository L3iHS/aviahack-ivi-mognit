import React, { useState } from 'react';
import { Icon, Sheet } from './ui';

export function groupsOf(interpretation) {
  const strict = interpretation?.strict || [];
  const wishes = [...(interpretation?.preferences || []), ...(interpretation?.situation || [])];
  return { strict, wishes, total: strict.length + wishes.length };
}

function Groups({ strict, wishes }) {
  return <div className="cond-groups">
    {strict.length > 0 && <section><h3>Точно нужно</h3><ul className="chips">{strict.map(c => <li key={c} className="chip strict">{c}</li>)}</ul></section>}
    {wishes.length > 0 && <section><h3>Хорошо бы</h3><ul className="chips">{wishes.map(c => <li key={c} className="chip wish">{c}</li>)}</ul></section>}
  </div>;
}

// Variant A: one compact button with the number of conditions, the full list opens in a right panel.
export function ConditionsButton({ interpretation, onOpen }) {
  const { total } = groupsOf(interpretation);
  if (!total) return null;
  return <button className="pill" onClick={e => onOpen(e.currentTarget)} aria-haspopup="dialog">
    <Icon.sliders/>Условия<span className="count">{total}</span></button>;
}

export function ConditionsPanel({ interpretation, onClose, opener }) {
  const { strict, wishes } = groupsOf(interpretation);
  return <Sheet label="Условия подборки" title="Условия подборки" onClose={onClose} opener={opener}>
    <Groups strict={strict} wishes={wishes}/></Sheet>;
}

// Variant B: the most important conditions sit in a line under the query, the rest unfolds in place.
export function ConditionsRow({ interpretation, visible = 3 }) {
  const [open, setOpen] = useState(false);
  const { strict, wishes, total } = groupsOf(interpretation);
  if (!total) return null;
  const all = [...strict.map(label => ({ label, kind: 'strict' })), ...wishes.map(label => ({ label, kind: 'wish' }))];
  const head = all.slice(0, visible);
  const hidden = total - head.length;
  return <div className={'cond-row' + (open ? ' open' : '')}>
    <div id="cond-more">{open ? <Groups strict={strict} wishes={wishes}/>
      : <ul className="chips">{head.map(c => <li key={c.label} className={'chip ' + c.kind}>{c.label}</li>)}</ul>}</div>
    {hidden > 0 && <button className="link-btn" aria-expanded={open} aria-controls="cond-more" onClick={() => setOpen(v => !v)}>
      {open ? 'Свернуть' : 'Ещё ' + hidden}<Icon.chevron className={open ? 'flip' : ''}/></button>}</div>;
}
