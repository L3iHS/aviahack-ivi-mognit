import React, { useEffect, useRef, useState } from 'react';
import { safeUrl } from './search';

export function Modal({ title, drawer, children, close }) {
  const ref = useRef(null);
  useEffect(() => {
    const dialog = ref.current;
    const opener = document.activeElement;
    dialog.showModal();
    document.body.classList.add('lock');
    return () => { dialog.close(); document.body.classList.remove('lock');
      if (opener?.isConnected) opener.focus(); };
  }, []);
  return <dialog ref={ref} className={(drawer ? 'drawer' : 'sheet') + ' open'} aria-label={title}
    onCancel={e => { e.preventDefault(); close(); }} onClick={e => { if (e.target === ref.current) close(); }}>
    <div className="sheet-in"><div className="sheet-top"><span className="h5">{title}</span>
      <button className="close" aria-label="Закрыть" onClick={close}>×</button></div>{children}</div>
  </dialog>;
}

function Poster({ item, className = '' }) {
  const [failed, setFailed] = useState(false);
  const url = safeUrl(item.poster);
  return url && !failed ? <img className={className} src={url} alt="" onError={() => setFailed(true)} />
    : <span className={'placeholder ' + className}>{item.title}</span>;
}

function metadata(it) {
  const years = it.year_to && it.year_from && it.year_to !== it.year_from ? it.year_from + '–' + it.year_to : it.year_from || it.year_to;
  return [years, { movie: 'Фильм', series: 'Сериал' }[it.kind], it.country, it.age != null && it.age + '+'].filter(Boolean);
}

function Meta({ item }) {
  return <div className="metaline">{item.rating != null && <span className="r">Рейтинг {item.rating}</span>}{metadata(item).map(m => <span key={m}>{m}</span>)}</div>;
}

export function Card({ hit, index, open, diverse = false }) {
  const it = hit.item;
  const firstReason = hit.reasons?.find(r => r.kind !== 'caveat') || hit.reasons?.[0];
  const reason = firstReason?.kind === 'scene'
    ? (firstReason.match_kind === 'semantic' ? 'Похожий по смыслу фрагмент субтитров' : 'Найден фрагмент субтитров по запросу')
    : firstReason?.text;
  if (index === 0) return <button className="feat" onClick={open} aria-label={'Подробнее: ' + it.title}>
    {safeUrl(it.poster) && <img className="bd" src={safeUrl(it.poster)} alt="" onError={e => { e.currentTarget.hidden = true; }} />}
    <div className="feat-in"><Poster item={it} className="p"/><div className="feat-txt">{!diverse && <span className="badge">Лучшее совпадение</span>}
      <h2>{it.title}</h2><Meta item={it}/>{reason && <p className="why"><b>Почему подходит.</b> {reason}</p>}<span className="btn pri">Подробнее</span></div></div></button>;
  return <button className={index < 3 ? 'tall' : 'tile'} onClick={open}><div className="pw"><Poster item={it}/>
    <span className="rank">{hit.rank || index + 1}</span>{it.rating != null && <span className="rate">{it.rating}</span>}</div>
    <h3>{it.title}</h3><span className="sm">{metadata(it).join(' · ')}</span>{reason && <span className="why">{reason}</span>}</button>;
}

function timestamp(ms) {
  if (!Number.isFinite(ms) || ms < 0) return '';
  const seconds = Math.floor(ms / 1000);
  return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
}

function reasonSource(reason) {
  const [origin, field] = (reason.source || '').split(':');
  if (origin === 'subtitles') return field || 'Субтитры';
  if (origin === 'wikidata') return 'Wikidata · актёрский состав';
  if (origin === 'mood') return field === 'catalog' ? 'Текстовый профиль по каталогу' : 'Текстовый профиль по субтитрам';
  if (origin === 'ivi' && field === 'cast') return 'Иви · актёрский состав';
  if (origin === 'ivi' && field === 'duration') return 'Иви · длительность';
  if (origin === 'catalog') return 'Карточка Иви';
  if (origin === 'enrich') return 'Разбор данных каталога';
  if (origin === 'pathe') return 'Описание Pathé';
  return 'Источник';
}

function Reason({ reason }) {
  const source = reasonSource(reason);
  const href = safeUrl(reason.url);
  const from = timestamp(reason.start_ms);
  const to = timestamp(reason.end_ms);
  return <div className="src"><p>{reason.text}</p><small>
    {href ? <a href={href} target="_blank" rel="noreferrer">{source}</a> : source}
    {from && ` · ${[from, to].filter(Boolean).join('–')} (${reason.time_label})`}
    {reason.release && ` · версия ${reason.release}`}
  </small></div>;
}

export function Details({ hit, close }) {
  const it = hit.item;
  const url = safeUrl(it.url, true);
  return <Modal title="Почему подходит" close={close}><div className="sh-hero"><Poster item={it}/><div><h2>{it.title}</h2><Meta item={it}/></div></div>
    {hit.reasons?.map((reason, i) => <Reason reason={reason} key={i}/>)}
    {it.synopsis && <p>{it.synopsis}</p>}{url && <a className="btn pri" href={url} target="_blank" rel="noreferrer">Открыть на Иви</a>}</Modal>;
}
