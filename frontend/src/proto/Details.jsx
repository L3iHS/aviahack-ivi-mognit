import React from 'react';
import { fmtRating, metaParts, Poster, safeUrl, Sheet } from './ui';

const matchLabel = { literal: 'Дословно', approximate: 'Приблизительно', semantic: 'По смыслу' };

function mmss(ms) {
  if (!Number.isFinite(ms) || ms < 0) return '';
  const s = Math.floor(ms / 1000);
  return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
}

export default function Details({ hit, onClose, opener }) {
  const { item, reasons = [] } = hit;
  const why = reasons.find(r => r.kind !== 'scene');
  const scene = reasons.find(r => r.kind === 'scene');
  const sourceHref = safeUrl(why?.url);
  const open = safeUrl(item.url);
  const time = scene && mmss(scene.start_ms);
  return <Sheet label={'Подробности: ' + item.title} title="О фильме" onClose={onClose} opener={opener} className="details"
    footer={open && <a className="btn primary" href={open} target="_blank" rel="noreferrer">Открыть на Иви<span className="sr"> (в новой вкладке)</span></a>}>
    <header className="d-head"><Poster item={item} className="d-poster"/>
      <div><h3>{item.title}</h3>
        <p className="meta">{metaParts(item).map(m => <span key={m}>{m}</span>)}{item.rating != null && <span className="rating">{fmtRating(item.rating)}</span>}</p></div></header>
    {why && <section className="d-why"><h4>Почему подходит</h4>
      <p>{why.text}{sourceHref && <> <a className="src-link" href={sourceHref} target="_blank" rel="noreferrer">Карточка на Иви<span className="sr"> (в новой вкладке)</span></a></>}</p></section>}
    {scene && <figure className="quote"><span className={'match ' + scene.match_kind}>{matchLabel[scene.match_kind] || 'Найдено'}</span>
      <blockquote>«{scene.text}»</blockquote>
      <figcaption>{[scene.source, scene.release && 'релиз ' + scene.release, time && time + ' ' + (scene.time_label || 'в дорожке')].filter(Boolean).join(' · ')}</figcaption></figure>}
    {item.synopsis && <section><h4>Синопсис</h4><p>{item.synopsis}</p></section>}
    {item.details && <details className="d-more"><summary>Справочные детали</summary>
      <dl>{[['Оригинальное название', item.details.original], ['Режиссёр', item.details.director], ['Жанры', item.details.genres], ['В ролях', item.cast?.join(', ')]]
        .filter(([, v]) => v).map(([k, v]) => <React.Fragment key={k}><dt>{k}</dt><dd>{v}</dd></React.Fragment>)}</dl></details>}
  </Sheet>;
}
