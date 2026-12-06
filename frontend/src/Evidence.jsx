import React, { useState } from 'react';
import { safeUrl } from './search';

export function stillUrl(reason) {
  return /^\/api\/stills\/[a-zA-Z0-9._:-]+\.jpg$/.test(reason?.image_url || '') ? reason.image_url : null;
}

export function StillImage({ reason, large = false }) {
  const [failed, setFailed] = useState(false);
  if (!stillUrl(reason) || failed) return null;
  return <img className={large ? 'still-large' : 'still-thumb'} src={reason.image_url}
    alt={reason.text} loading="lazy" onError={() => setFailed(true)}/>;
}

export function ArcDisclosure({ arc }) {
  const [open, setOpen] = useState(false);
  const points = arc.points || [];
  if (!points.length) return null;
  const height = 88;
  const margin = 6;
  const max = Math.max(.12, ...points.map(point => Math.abs(point.valence_smooth || 0)));
  const xy = (point, i) => [margin + i * (260 - 2 * margin) / Math.max(1, points.length - 1),
    height / 2 - (point.valence_smooth || 0) * (height / 2 - margin) / max];
  const shapeLabels = {
    rags_to_riches: 'Из грязи в князи', riches_to_rags: 'Трагедия', man_in_hole: 'Человек в яме',
    icarus: 'Икар', cinderella: 'Золушка', oedipus: 'Эдип',
  };
  return <div className="arc-disclosure">
    <button className="btn arc-button" type="button" aria-expanded={open} onClick={() => setOpen(!open)}>
      Форма сюжета <small>может раскрыть финал</small>
    </button>
    {open && <div className="arc-graph">
      <strong>{shapeLabels[arc.shape?.code] || 'Форма не определена'}</strong>
      <svg viewBox="0 0 260 88" role="img" aria-label={arc.description || 'Эмоциональная окраска реплик по времени'}>
        <line x1="6" x2="254" y1="44" y2="44" className="arc-baseline"/>
        {points.slice(1).map((next, i) => {
          const [x1, y1] = xy(points[i], i);
          const [x2, y2] = xy(next, i + 1);
          const sparse = points[i].sparse || next.sparse;
          return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} className={sparse ? 'arc-line sparse' : 'arc-line'}/>;
        })}
      </svg>
      <div className="arc-labels"><span>Начало</span><span>Середина</span><span>Конец</span></div>
      {(arc.caveats || []).map(text => <p key={text}>{text}</p>)}
    </div>}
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

export function Reason({ reason }) {
  if (reason.kind === 'still') {
    const source = safeUrl(reason.source_page);
    return <figure className="src still-evidence">
      <StillImage key={reason.image_id} reason={reason} large/>
      <figcaption>{reason.text}</figcaption>
      <small>Кадр подобран по описанию, время в фильме не указано
        {source && <> · <a href={source} target="_blank" rel="noreferrer">Источник кадра</a></>}
      </small>
    </figure>;
  }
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
