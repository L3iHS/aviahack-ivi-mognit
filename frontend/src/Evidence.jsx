import React, { useId, useState } from 'react';
import { safeUrl } from './search';

export function stillUrl(reason) {
  return /^\/api\/stills\/[a-zA-Z0-9._:-]+\.jpg$/.test(reason?.image_url || '') ? reason.image_url : null;
}

export function StillImage({ reason, large = false }) {
  const [failed, setFailed] = useState(false);
  if (!stillUrl(reason) || failed) return null;
  return <img className={large ? 'still-large' : 'still-thumb'} src={reason.image_url}
    alt={large ? '' : reason.text} loading="lazy" onError={() => setFailed(true)}/>;
}

function hasCurve(arc) {
  return Array.isArray(arc?.points) && arc.points.length >= 2
    && arc.points.every(point => Number.isFinite(point?.valence_smooth));
}

function ArcPlot({ arc }) {
  const { points } = arc;
  const max = Math.max(.12, ...points.map(point => Math.abs(point.valence_smooth)));
  const x = i => 4 + i * 252 / (points.length - 1);
  const y = point => 44 - point.valence_smooth * 38 / max;
  return <>
    <svg className="arc-plot" viewBox="0 0 260 88" preserveAspectRatio="none" role="img"
      aria-label={arc.description || 'Эмоциональная окраска реплик по ходу фильма'}>
      <line x1="4" x2="256" y1="44" y2="44" className="arc-baseline"/>
      {points.slice(1).map((next, i) => <line key={i} x1={x(i)} y1={y(points[i])} x2={x(i + 1)} y2={y(next)}
        className={points[i].sparse || next.sparse ? 'arc-line sparse' : 'arc-line'}/>)}
    </svg>
    <span className="arc-labels"><span>Начало</span><span>Середина</span><span>Конец</span></span>
  </>;
}

export function ArcPreview({ arc }) {
  if (!hasCurve(arc)) return null;
  return <span className="arc-preview">
    <span className="arc-heading">Форма сюжета <small>по репликам</small></span>
    <ArcPlot arc={arc}/>
  </span>;
}

const shapeLabels = {
  rags_to_riches: 'Из грязи в князи', riches_to_rags: 'Трагедия', man_in_hole: 'Человек в яме',
  icarus: 'Икар', cinderella: 'Золушка', oedipus: 'Эдип',
};

export function ArcDisclosure({ arc }) {
  const [open, setOpen] = useState(false);
  const id = useId();
  if (!hasCurve(arc)) return null;
  return <div className="arc-disclosure">
    <button className="arc-button" type="button" aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>
      <span>Форма сюжета</span><small>может раскрыть финал</small>
      <svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="m4 6 4 4 4-4"/></svg>
    </button>
    <div id={id} className="arc-graph" hidden={!open}>
      <span className="arc-heading">{shapeLabels[arc.shape?.code] || 'Форма не определена'}</span>
      <ArcPlot arc={arc}/>
      {arc.caveats?.map(text => <p key={text}>{text}</p>)}
    </div>
  </div>;
}

function timestamp(ms) {
  if (!Number.isFinite(ms) || ms < 0) return '';
  const seconds = Math.floor(ms / 1000);
  return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
}

function reasonSource(reason) {
  const [origin, field] = (reason.source || '').split(':');
  if (reason.kind === 'arc') return 'Эмоциональная дуга по репликам';
  if (origin === 'subtitles') return field || 'Субтитры';
  if (origin === 'song') return reason.lyrics_source ? 'Песня из фильма · текст по источнику' : 'Песня из фильма';
  if (origin === 'rottentomatoes') return 'Rotten Tomatoes · критики и зрители';
  if (reason.layer === 'episode') return 'Иви · описание серии';
  if (reason.layer === 'season_description') return 'Иви · описание сезона';
  if (reason.layer === 'description') return 'Иви · описание';
  if (origin === 'wikidata') return 'Wikidata · актёрский состав';
  if (origin === 'mood') {
    if (field === 'catalog') return 'Текстовый профиль по каталогу';
    if (field === 'ivi-description') return 'Текстовый профиль по описанию Иви';
    if (field === 'subtitles' || field === 'subtitle-part') return 'Текстовый профиль по субтитрам';
    return 'Текстовый профиль';
  }
  if (origin === 'ivi' && field === 'cast') return 'Иви · актёрский состав';
  if (origin === 'ivi' && field === 'duration') return 'Иви · длительность';
  if (origin === 'pathe') return 'Описание Pathé';
  return '';
}

export function Reason({ reason }) {
  const href = (reason.kind === 'still' && safeUrl(reason.source_page)) || safeUrl(reason.url);
  const text = href ? <a href={href} target="_blank" rel="noreferrer">{reason.text}</a> : reason.text;
  if (reason.kind === 'still') {
    return <figure className="src still-evidence">
      <StillImage key={reason.image_id} reason={reason} large/>
      <figcaption>{text}</figcaption>
      <small>Кадр подобран по описанию, время в фильме не указано</small>
    </figure>;
  }
  if (reason.kind === 'song') {
    const fragment = reason.matched_line || reason.quote;
    const lyrics = safeUrl(reason.lyrics_source);
    return <div className="src song-evidence">
      <span className="song-badge">Песня</span>
      <p>{text}</p>
      {fragment && <blockquote className="song-line">{fragment}</blockquote>}
      <small>{[reasonSource(reason), reason.verified === false && 'связь с фильмом не подтверждена'].filter(Boolean).join(' · ')}
        {lyrics && <> · <a href={lyrics} target="_blank" rel="noreferrer">источник текста</a></>}</small>
    </div>;
  }
  const from = timestamp(reason.start_ms);
  const to = timestamp(reason.end_ms);
  const details = [
    reason.match_kind === 'semantic' && 'Совпадение по смыслу', reason.season, reason.episode, reasonSource(reason),
    from && `${[from, to].filter(Boolean).join('–')} (${reason.time_label || 'время в дорожке'})`,
    reason.release && `версия ${reason.release}`,
  ].filter(Boolean);
  return <div className="src"><p>{text}</p>{details.length > 0 && <small>{details.join(' · ')}</small>}</div>;
}
