import React, { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { safeUrl } from './search';
import { leadArtwork } from './leadArtwork';
import { ArcGraph, ArcPreview, hasCurve, isContextMatch, Reason, reasonText, StillImage, stillUrl } from './Evidence';
import Discussion, { aboutItem, BotIcon } from './Discussion';

export function Modal({ title, drawer, children, close, cancel = close, className = '' }) {
  const ref = useRef(null);
  const heading = useRef(null);
  useLayoutEffect(() => {
    const dialog = ref.current;
    const opener = document.activeElement;
    heading.current.autofocus = true;
    dialog.showModal();
    return () => {
      dialog.close();
      if (opener?.isConnected) opener.focus({ preventScroll: true });
    };
  }, []);
  return <dialog ref={ref} className={[drawer ? 'drawer' : 'sheet', className].join(' ')} aria-label={title}
    onCancel={e => { e.preventDefault(); cancel(); }} onClick={e => { if (e.target === ref.current) close(); }}>
    <div className="sheet-in"><header className="sheet-top"><h2 className="sheet-label" tabIndex={-1} ref={heading}>{title}</h2>
      <button className="close" type="button" aria-label="Закрыть" onClick={close}>×</button></header>{children}</div>
  </dialog>;
}

function Poster({ item, lazy = false }) {
  const src = safeUrl(item.poster);
  const [failed, setFailed] = useState(false);
  return <span className="poster">
    <span className="poster-fallback" aria-hidden="true">{item.title}</span>
    {src && !failed && <img src={src} alt="" loading={lazy ? 'lazy' : 'eager'} onError={() => setFailed(true)}/>}
  </span>;
}

function Meta({ item, compact = false }) {
  const years = item.year_from && item.year_to && item.year_from !== item.year_to
    ? item.year_from + '–' + item.year_to : item.year_from || item.year_to;
  const labels = [years, { movie: 'Фильм', series: 'Сериал' }[item.kind]];
  if (!compact) labels.push(item.country, item.age != null && item.age + '+', item.rating != null && 'рейтинг\u00a0' + item.rating);
  return <span className="metaline">{labels.filter(Boolean).join(' · ')}</span>;
}

function summary(hit) {
  const reason = hit.reasons?.find(r => r.kind === 'still') || hit.reasons?.find(r => r.kind !== 'caveat') || hit.reasons?.[0];
  if (reason?.kind === 'song') return 'Песня «' + reason.song_title + '»' + (reason.artist ? ' · ' + reason.artist : '');
  if (reason?.kind === 'scene') return reason.match_kind === 'semantic'
    ? 'Похожий по смыслу фрагмент субтитров' : 'Найден фрагмент субтитров по запросу';
  return reasonText(reason);
}

function LeadArt({ poster, artwork }) {
  const [src, setSrc] = useState(artwork?.src ?? poster);
  const [image, setImage] = useState(null);
  const ratio = image?.ratio;
  const preferred = src && src === artwork?.src ? artwork : null;

  function useFallback() {
    setImage(null);
    setSrc(preferred && poster !== src ? poster : null);
  }

  return <div className="lead-art" aria-hidden="true" data-format={ratio && (ratio < 1 ? 'portrait' : 'landscape')}
    data-prepared={preferred ? '' : undefined} style={ratio && {
      '--art-ratio': ratio, '--art-focus-x': preferred?.focusX, '--art-focus-y': preferred?.focusY, '--art-zoom': preferred?.zoom,
    }}>
    {ratio < 1 && <div className="lead-atmosphere" style={{ backgroundImage: `url(${JSON.stringify(image.src)})` }}/>}
    {src && <img key={src} src={src} alt="" fetchPriority="high"
      onLoad={event => {
        const { naturalWidth, naturalHeight, currentSrc } = event.currentTarget;
        if (naturalHeight) setImage({ ratio: naturalWidth / naturalHeight, src: currentSrc });
      }} onError={useFallback}/>}
    <div className="lead-shade"/>
  </div>;
}

export function LeadBanner({ hit, header, open, selectionId }) {
  const warningId = useId();
  const poster = safeUrl(hit?.item.poster);
  const matchedStill = hit?.reasons?.some(r => r.kind === 'still' && stillUrl(r));
  const reason = matchedStill ? 'Кадр найден по описанию' : hit && summary(hit);
  return <section className={'lead-banner' + (hit ? ' has-art' : '')} aria-label={hit ? 'Первая рекомендация' : 'Поиск'}>
    {hit && <LeadArt key={selectionId + ':' + hit.item.uid + ':' + poster}
      poster={poster} artwork={leadArtwork.get(hit.item.uid)}/>}
    {header}
    {hit && <div className="lead-result edge">
      <h2>{hit.item.title}</h2><Meta item={hit.item}/>
      {reason && <span className="lead-reason">{reason}</span>}
      <div className="lead-actions">
        <button className="movie-result detail-action" type="button" aria-haspopup="dialog"
          aria-label={'Подробнее: ' + hit.item.title} onClick={e => open(hit, e.currentTarget)}>Подробности</button>
        {hasCurve(hit.arc) && <button className="story-action" type="button" aria-haspopup="dialog"
          aria-label="Форма сюжета" aria-describedby={warningId} onClick={e => open({ storyArc: hit.arc, title: hit.item.title }, e.currentTarget)}>
          Форма сюжета<small id={warningId}>может раскрыть финал</small>
        </button>}
      </div>
    </div>}
  </section>;
}

function measurePreview(box) {
  const rect = box.getBoundingClientRect();
  const margin = 16;
  const width = Math.min(rect.width + 276, document.documentElement.clientWidth - 2 * margin);
  const height = Math.min(rect.height + 66, window.innerHeight - 2 * margin);
  const left = Math.max(margin, Math.min(rect.left - 12, document.documentElement.clientWidth - margin - width));
  const assistant = document.querySelector('.discuss')?.getBoundingClientRect();
  const aboveAssistant = assistant && left < assistant.right && left + width > assistant.left
    && assistant.top >= height + 2 * margin;
  const bottom = aboveAssistant ? assistant.top : window.innerHeight;
  const top = Math.max(margin, Math.min(rect.top - 12, bottom - margin - height));
  return {
    '--poster-width': rect.width + 'px', '--poster-height': rect.height + 'px', '--preview-width': width + 'px',
    '--preview-height': height + 'px', '--preview-x': left - rect.left + 'px', '--preview-y': top - rect.top + 'px',
  };
}

export function PosterCard({ hit, open, eager }) {
  const item = hit.item;
  const box = useRef(null);
  const button = useRef(null);
  const delay = useRef(null);
  const [preview, setPreview] = useState(null);
  const reason = summary(hit);
  const still = hit.reasons?.find(r => r.kind === 'still');
  function closePreview() { clearTimeout(delay.current); setPreview(null); }
  function showPreview(event) {
    if (event.pointerType !== 'mouse' || !matchMedia('(hover: hover) and (min-width: 600px)').matches) return;
    clearTimeout(delay.current);
    delay.current = setTimeout(() => { if (box.current) setPreview(measurePreview(box.current)); }, 220);
  }
  useEffect(() => () => clearTimeout(delay.current), []);
  useEffect(() => {
    if (!preview) return;
    const keydown = event => { if (event.key === 'Escape') closePreview(); };
    window.addEventListener('keydown', keydown);
    window.addEventListener('scroll', closePreview, { passive: true });
    window.addEventListener('resize', closePreview);
    return () => {
      window.removeEventListener('keydown', keydown);
      window.removeEventListener('scroll', closePreview);
      window.removeEventListener('resize', closePreview);
    };
  }, [preview]);
  function details() { closePreview(); open(hit, button.current); }
  return <article className="poster-card" data-preview={preview ? 'open' : undefined} onPointerLeave={closePreview}>
    <button ref={button} type="button" className="movie-result poster-button" onClick={details} onBlur={closePreview}
      aria-label={'Подробнее: ' + item.title}>
      <span className="poster-box" ref={box} onPointerEnter={showPreview}><Poster item={item} lazy={!eager}/></span>
      <h2>{item.title}</h2><Meta item={item} compact/>
      {reason && <span className="tile-reason">{reason}</span>}
    </button>
    {still && <div className="tile-still"><StillImage reason={still}/><small>Кадр по описанию, время в фильме не указано</small></div>}
    {preview && <button type="button" className="card-preview" style={preview} tabIndex={-1} aria-hidden="true" onPointerDown={e => e.preventDefault()} onClick={details}>
      <span className="preview-media"><Poster item={item}/><span className="preview-action">Подробнее</span></span>
      <span className="preview-copy"><strong className="preview-title">{item.title}</strong><Meta item={item}/>
        {reason && <span className="preview-reason">{reason}</span>}
        <ArcPreview arc={hit.arc}/>
      </span>
    </button>}
  </article>;
}

function Synopsis({ text }) {
  const [expanded, setExpanded] = useState(true);
  const id = useId();
  return <div className="synopsis-disclosure">
    <button className="synopsis-toggle" type="button" aria-expanded={expanded} aria-controls={id} onClick={() => setExpanded(!expanded)}>
      Описание<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>
    </button>
    <div className="synopsis-panel" id={id} aria-hidden={!expanded}>
      <div><p className="synopsis">{text}</p></div>
    </div>
  </div>;
}

export function Details({ hit, close, chat }) {
  const item = hit.item;
  const url = safeUrl(item.url, true);
  const reasons = hit.reasons || [];
  const showStory = hasCurve(hit.arc);
  const [asking, setAsking] = useState(false);
  const [question, setQuestion] = useState('');
  const trigger = useRef(null);
  function closeAssistant() {
    setAsking(false);
    requestAnimationFrame(() => trigger.current?.focus({ preventScroll: true }));
  }
  const assistant = chat && <button ref={trigger} type="button" className="film-assistant" title={'Спросить ' + aboutItem(item)}
    aria-expanded={asking} aria-controls={asking ? 'film-discussion' : undefined}
    aria-label={'Спросить ' + aboutItem(item) + ' «' + item.title + '»'} onClick={() => setAsking(true)}><BotIcon/></button>;
  const discussion = asking && chat && <Discussion {...chat} scope={item} close={closeAssistant} value={question} change={setQuestion}
    submit={text => { setQuestion(''); chat.submit(text, item); }}/>;
  return <Modal title="Почему подходит" className={'details-sheet' + (showStory ? ' has-story' : '')} close={close} cancel={asking ? closeAssistant : close}>
    <div className="detail-content">
      <div className="detail-media">
        <Poster item={item}/>
        {(url || assistant) && <div className="detail-actions">
          {url && <a className="ivi-link" href={url} target="_blank" rel="noreferrer" aria-label="Открыть на Иви" title="Открыть на Иви">
            <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M7 4v16l13-8z"/></svg><span>Иви</span></a>}
          {assistant}
          {discussion}
        </div>}
      </div>
      <div className="detail-heading">
        <h2>{item.title}</h2><Meta item={item}/>
      </div>
      {showStory && <section className="detail-story">
        <ArcGraph arc={hit.arc} title="Форма сюжета"/>
      </section>}
      <div className="detail-body">
        {item.synopsis && <Synopsis text={item.synopsis}/>}
        {reasons.length > 0 && <ul className="evidence" aria-label="Основания рекомендации">
          {reasons.map((reason, i) => <li className={isContextMatch(reason) ? 'evidence-match' : undefined} key={i}><Reason reason={reason}/></li>)}
        </ul>}
      </div>
    </div>
  </Modal>;
}
