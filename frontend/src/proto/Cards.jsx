import React from 'react';
import { fmtRating, Icon, metaParts, Poster } from './ui';

const matchLabel = { literal: 'Дословная реплика', approximate: 'Приблизительная реплика', semantic: 'Похожая по смыслу реплика' };

export function Card({ hit, lead, onOpen, onDiscuss }) {
  const { item, reasons = [] } = hit;
  const why = reasons.find(r => r.kind !== 'scene');
  const scene = reasons.find(r => r.kind === 'scene');
  return <article className={'card' + (lead ? ' lead' : '')} data-uid={item.uid}>
    <Poster item={item} className="card-poster"/>
    <div className="card-copy">
      <h3><button className="card-open" onClick={e => onOpen(hit, e.currentTarget)}>{item.title}</button></h3>
      <p className="meta">{item.rating != null && <span className="rating">{fmtRating(item.rating)}</span>}{metaParts(item).map(m => <span key={m}>{m}</span>)}</p>
      {why && <p className="why">{why.text}</p>}
      {scene && <p className="found"><Icon.play/>{matchLabel[scene.match_kind] || 'Найден фрагмент субтитров'}</p>}
      <button className="mini-btn" onClick={e => onDiscuss(hit, e.currentTarget)}><Icon.chat width="16" height="16"/>Обсудить</button>
    </div></article>;
}
