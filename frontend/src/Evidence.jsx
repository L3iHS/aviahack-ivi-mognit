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

export function hasCurve(arc) {
  return Array.isArray(arc?.points) && arc.points.length >= 2
    && arc.points.every(point => Number.isFinite(point?.valence_smooth));
}

const toneLevels = [
  { value: 1, label: 'Позитивнее' },
  { value: 0, label: 'Средний тон' },
  { value: -1, label: 'Негативнее' },
];

function ArcPlot({ arc, heading }) {
  const descriptionId = useId();
  const { points } = arc;
  const max = Math.max(.12, ...points.map(point => Math.abs(point.valence_smooth)));
  const height = 88;
  const x = i => 4 + i * 252 / (points.length - 1);
  const y = relativeTone => height / 2 - relativeTone * 38;
  const pointY = point => y(point.valence_smooth / max);
  return <span className="arc-chart">
    <span className="arc-caption" aria-hidden="true">
      {heading && <strong className="arc-heading">{heading}</strong>}
      <span className="arc-axis-title">Тон реплик</span>
    </span>
    <span className="arc-y-labels" aria-hidden="true">
      {toneLevels.map(({ value, label }) => <span key={value} style={{ top: `${100 * y(value) / height}%` }}>{label}</span>)}
    </span>
    <svg className="arc-plot" viewBox={`0 0 260 ${height}`} preserveAspectRatio="none" role="img"
      aria-label={arc.description || 'Эмоциональная окраска реплик по ходу фильма'} aria-describedby={descriptionId}>
      <desc id={descriptionId}>
        Слева направо — от начала к концу фильма. Чем выше линия, тем позитивнее тон реплик.
        Средняя линия показывает средний тон реплик этого фильма и соответствует нулю шкалы.
      </desc>
      {toneLevels.map(({ value }) => <line key={value} x1="4" x2="256" y1={y(value)} y2={y(value)}
        className={value === 0 ? 'arc-guide arc-baseline' : 'arc-guide'}/>)}
      {points.slice(1).map((next, i) => <line key={i} x1={x(i)} y1={pointY(points[i])} x2={x(i + 1)} y2={pointY(next)}
        className={points[i].sparse || next.sparse ? 'arc-line sparse' : 'arc-line'}/>)}
    </svg>
    <span className="arc-labels" aria-hidden="true"><span>Начало</span><span>Середина</span><span>Конец</span></span>
  </span>;
}

export function ArcPreview({ arc }) {
  if (!hasCurve(arc)) return null;
  return <span className="arc-preview">
    <ArcPlot arc={arc} heading="Форма сюжета"/>
  </span>;
}

const shapeLabels = {
  rags_to_riches: 'Из грязи в князи', riches_to_rags: 'Трагедия', man_in_hole: 'Человек в яме',
  icarus: 'Икар', cinderella: 'Золушка', oedipus: 'Эдип',
};

export function ArcGraph({ arc, title }) {
  return <div className="arc-graph">
    <h3>{title}</h3><span className="arc-warning">может раскрыть финал</span>
    <ArcPlot arc={arc}/>
    <strong className="arc-heading">{shapeLabels[arc.shape?.code] || 'Форма не определена'}</strong>
    {arc.caveats?.map(text => <p key={text}>{text}</p>)}
  </div>;
}

export function reasonText(reason) {
  if (!reason?.text) return reason?.text;
  const { text, source } = reason;
  switch (source) {
    case 'mood:catalog': {
      // The search response and saved results carry the catalogue's diagnostic wording.
      const mood = /^Текстовые признаки: ([^(]+) \((.*)\)\. Интерпретация каталога\.$/u.exec(text);
      if (!mood) return text;
      const tone = mood[1].replaceAll('/', ' или ');
      const tags = /(?:^|; )теги и плашки Иви: ([^;]+)/u.exec(mood[2])?.[1];
      return `Похоже на ${tone} кино.` + (tags ? ` На Иви — ${tags.split(', ').map(tag => `«${tag}»`).join(', ')}.` : '');
    }
    case 'mood:subtitles':
      return text.replace(/(?: в \d+ частях дорожки из трёх|: \d+ разнесённых частей дорожки\. Интерпретация текста субтитров, не оценка всего фильма)\.$/u, '.');
    case 'mood:subtitle-part':
      return text.replace(/ в \d+ разнесённых интервалах \(например, [^)]+\)\.$/u, '.');
    case 'enrich:concepts':
      return text.replace(' (обогащение, по смыслу): ', ': ');
    case 'enrich:extras':
      return text.replace(/^(?:в обогащении|обогащение каталога): /u, 'Совпали метки — ')
        .split(' | ').map(part => part.split('; правило ')[0]).join(' · ');
    default:
      return text;
  }
}

const contextKinds = new Set(['text', 'story', 'theme', 'scene', 'still', 'song', 'mood', 'arc', 'occasion']);

export function isContextMatch(reason) {
  return (contextKinds.has(reason.kind) && reason.source !== 'catalog:title') ||
    ['description', 'season_description', 'episode'].includes(reason.layer);
}

function reasonSource(reason) {
  const [origin, field] = (reason.source || '').split(':');
  if (reason.kind === 'arc') return 'Эмоциональная дуга по репликам';
  if (origin === 'song') return reason.lyrics_source ? 'Песня из фильма · текст по источнику' : 'Песня из фильма';
  if (origin === 'rottentomatoes') return 'Rotten Tomatoes · критики и зрители';
  if (reason.layer === 'episode') return 'Иви · описание серии';
  if (reason.layer === 'season_description') return 'Иви · описание сезона';
  if (reason.layer === 'description') return 'Иви · описание';
  if (origin === 'wikidata') return 'Wikidata · актёрский состав';
  if (origin === 'ivi' && field === 'cast') return 'Иви · актёрский состав';
  if (origin === 'ivi' && field === 'duration') return 'Иви · длительность';
  if (origin === 'pathe') return 'Описание Pathé';
  return '';
}

export function Reason({ reason }) {
  const href = (reason.kind === 'still' && safeUrl(reason.source_page)) || safeUrl(reason.url);
  const copy = reasonText(reason);
  const text = href ? <a href={href} target="_blank" rel="noreferrer">{copy}</a> : copy;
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
  const details = reason.kind === 'scene' ? [] : [
    reason.match_kind === 'semantic' && 'Совпадение по смыслу', reason.season, reason.episode, reasonSource(reason),
  ].filter(Boolean);
  return <div className="src"><p>{text}</p>{details.length > 0 && <small>{details.join(' · ')}</small>}</div>;
}
