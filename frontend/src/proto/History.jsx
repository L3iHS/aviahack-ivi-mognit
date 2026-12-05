import React, { useRef } from 'react';
import { Icon, Sheet } from './ui';

export default function History({ entries, onRestore, onRerun, onDelete, onClose, opener }) {
  const list = useRef(null);
  const closeRef = useRef(null);

  function remove(index) {
    const next = entries[index + 1] || entries[index - 1];
    onDelete(entries[index].id);
    requestAnimationFrame(() => {
      const target = next && list.current?.querySelector(`[data-id="${next.id}"] .history-query`);
      (target || list.current?.closest('dialog')?.querySelector('.close'))?.focus();
    });
  }

  return <Sheet label="История поисков" title="История" onClose={onClose} opener={opener}>
    {!entries.length && <p className="muted">Здесь появятся ваши запросы вместе с найденными подборками.</p>}
    <ul className="history-list" ref={list}>{entries.map((entry, i) => <li key={entry.id} data-id={entry.id} className="history-row">
      <button className="history-query" onClick={() => onRestore(entry)}>{entry.query}</button>
      <button className="icon-btn" data-tip="Повторить поиск" aria-label={'Повторить поиск: ' + entry.query} onClick={() => onRerun(entry)}><Icon.repeat/></button>
      <button className="icon-btn danger" data-tip="Удалить из истории" aria-label={'Удалить из истории: ' + entry.query} onClick={() => remove(i)}><Icon.trash/></button>
    </li>)}</ul>
  </Sheet>;
}
