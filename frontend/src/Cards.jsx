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
  return <span className={'poster ' + className}>
    <span className="poster-fallback" aria-hidden="true">{item.title}</span>
    {url && !failed && <img src={url} alt="" onError={() => setFailed(true)}/>}
  </span>;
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
  return <button className={'movie-result' + (index === 0 ? ' lead-result' : '')} onClick={open} aria-label={'Подробнее: ' + it.title}>
    <div className="movie-art"><Poster item={it}/></div>
    <div className="movie-copy">
      {index === 0 && !diverse && <span className="badge">Лучшее совпадение</span>}
      <h2>{it.title}</h2><Meta item={it}/>
      {reason && <p className="why"><b>Почему подходит</b>{reason}</p>}
      <span className="movie-detail">Подробнее <span aria-hidden="true">↗</span></span>
    </div></button>;
}

function timestamp(ms) {
  if (!Number.isFinite(ms) || ms < 0) return '';
  const seconds = Math.floor(ms / 1000);
  return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
}

function reasonSource(reason) {
  const [origin, field] = (reason.source || '').split(':');
  if (origin === 'subtitles') return field || 'Субтитры';
  if (origin === 'rottentomatoes') return 'Rotten Tomatoes · критики и зрители';
  if (reason.layer === 'episode') return 'Иви · описание серии';
  if (reason.layer === 'season_description') return 'Иви · описание сезона';
  if (reason.layer === 'description') return 'Иви · описание';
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
  const episode = [reason.season, reason.episode].filter(Boolean).join(' · ');
  return <div className="src"><p>{reason.text}</p><small>
    {reason.match_kind === 'semantic' && 'Совпадение по смыслу · '}
    {episode && <>{episode} · </>}
    {href ? <a href={href} target="_blank" rel="noreferrer">{source}</a> : source}
    {from && ` · ${[from, to].filter(Boolean).join('–')} (${reason.time_label || 'время в дорожке'})`}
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
