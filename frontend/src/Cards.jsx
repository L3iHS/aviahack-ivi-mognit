import React, { useEffect, useRef, useState } from 'react';
import { safeUrl } from './search';
import { ArcDisclosure, Reason, StillImage, stillUrl } from './Evidence';
import Discussion, { aboutItem, BotIcon } from './Discussion';

export function Modal({ title, drawer, children, close, className = '' }) {
  const ref = useRef(null);
  useEffect(() => {
    const dialog = ref.current;
    const opener = document.activeElement;
    dialog.showModal();
    return () => {
      dialog.close();
      if (opener?.isConnected) opener.focus({ preventScroll: true });
    };
  }, []);
  return <dialog ref={ref} className={[drawer ? 'drawer' : 'sheet', className].join(' ')} aria-label={title}
    onCancel={e => { e.preventDefault(); close(); }} onClick={e => { if (e.target === ref.current) close(); }}>
    <div className="sheet-in"><header className="sheet-top"><span className="sheet-label">{title}</span>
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
  if (!compact) labels.push(item.country, item.age != null && item.age + '+', item.rating != null && 'рейтинг ' + item.rating);
  return <span className="metaline">{labels.filter(Boolean).join(' · ')}</span>;
}

function summary(hit) {
  const reason = hit.reasons?.find(r => r.kind === 'still') || hit.reasons?.find(r => r.kind !== 'caveat') || hit.reasons?.[0];
  if (reason?.kind === 'scene') return reason.match_kind === 'semantic'
    ? 'Похожий по смыслу фрагмент субтитров' : 'Найден фрагмент субтитров по запросу';
  return reason?.text;
}

function LeadArt({ hit }) {
  const still = hit.reasons?.find(r => r.kind === 'still' && stillUrl(r));
  const sources = [stillUrl(still), safeUrl(hit.item.poster)].filter(Boolean);
  const [index, setIndex] = useState(0);
  return <div className="lead-art" aria-hidden="true">
    {sources[index] && <img src={sources[index]} alt="" data-poster={sources[index] === hit.item.poster || undefined} fetchPriority="high" onError={() => setIndex(index + 1)}/>}
    <div className="lead-shade"/>
  </div>;
}

export function LeadBanner({ hit, header, open, selectionId }) {
  const reason = hit && summary(hit);
  const matchedStill = hit?.reasons?.some(r => r.kind === 'still');
  return <section className={'lead-banner' + (hit ? ' has-art' : '')} aria-label={hit ? 'Первая рекомендация' : 'Поиск'}>
    {hit && <LeadArt key={selectionId + ':' + hit.item.uid} hit={hit}/>}
    {header}
    {hit && <>
      <button className="movie-result lead-result edge" type="button" onClick={e => open(hit, e.currentTarget)}
        aria-label={'Подробнее: ' + hit.item.title}>
        <h2>{hit.item.title}</h2><Meta item={hit.item}/>
        {reason && <span className="lead-reason">{reason}</span>}
        {matchedStill && <small className="still-note">Кадр подобран по описанию, время в фильме не указано</small>}
        <span className="detail-action">Подробности</span>
      </button>
      {hit.arc && <div className="lead-arc edge"><ArcDisclosure key={selectionId + ':' + hit.item.uid} arc={hit.arc}/></div>}
    </>}
  </section>;
}

function measurePreview(box) {
  const rect = box.getBoundingClientRect();
  const margin = 16;
  const width = Math.min(rect.width + 276, document.documentElement.clientWidth - 2 * margin);
  const height = Math.min(rect.height + 66, window.innerHeight - 2 * margin);
  const left = Math.max(margin, Math.min(rect.left - 12, document.documentElement.clientWidth - margin - width));
  const top = Math.max(margin, Math.min(rect.top - 12, window.innerHeight - margin - height));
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
    {hit.arc && <ArcDisclosure arc={hit.arc}/>}
    {preview && <button type="button" className="card-preview" style={preview} tabIndex={-1} aria-hidden="true" onPointerDown={e => e.preventDefault()} onClick={details}>
      <span className="preview-media"><Poster item={item}/><span className="preview-action">Подробнее</span></span>
      <span className="preview-copy"><strong>{item.title}</strong><Meta item={item}/>{reason && <span>{reason}</span>}</span>
    </button>}
  </article>;
}

export function Details({ hit, close, chat }) {
  const item = hit.item;
  const url = safeUrl(item.url, true);
  const reasons = hit.reasons || [];
  const primary = reasons.find(r => r.kind === 'still') || reasons.find(r => r.kind !== 'caveat') || reasons[0];
  const sourceUrl = safeUrl(primary?.kind === 'still' ? primary.source_page : primary?.url);
  const [asking, setAsking] = useState(false);
  const [question, setQuestion] = useState('');
  const trigger = useRef(null);
  function closeAssistant() {
    setAsking(false);
    requestAnimationFrame(() => trigger.current?.focus({ preventScroll: true }));
  }
  return <Modal title="Почему подходит" className="details-sheet" close={close}>
    <div className="detail-content">
      <div className="detail-hero">
        <div className="detail-media"><Poster item={item}/>
          <div className="detail-tools">
            {url && <a className="ivi-link" href={url} target="_blank" rel="noreferrer" aria-label="Открыть на Иви" title="Открыть на Иви">
              <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M7 4v16l13-8z"/></svg><span>Иви</span></a>}
            {sourceUrl && <a className="source-link" href={sourceUrl} target="_blank" rel="noreferrer" aria-label="Источник подтверждения" title="Источник подтверждения">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M14 4h6v6m0-6L10 14m8 0v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>
              </svg></a>}
            {chat && <button ref={trigger} type="button" className="film-assistant" title={'Спросить ' + aboutItem(item)}
              aria-expanded={asking} aria-label={'Спросить ' + aboutItem(item) + ' «' + item.title + '»'} onClick={() => setAsking(true)}><BotIcon/></button>}
          </div>
        </div>
        <div className="detail-copy"><h2>{item.title}</h2><Meta item={item}/>
          {primary && <Reason reason={primary}/>}
        </div>
      </div>
      <div className="evidence">{reasons.filter(r => r !== primary).map((reason, i) => <Reason reason={reason} key={i}/>)}</div>
      {item.synopsis && <details className="synopsis"><summary>Описание</summary><p>{item.synopsis}</p></details>}
      {hit.arc && <ArcDisclosure arc={hit.arc}/>}
    </div>
    {asking && chat && <Discussion {...chat} scope={item} close={closeAssistant} value={question} change={setQuestion}
      submit={text => { setQuestion(''); chat.submit(text, item); }}/>}
  </Modal>;
}
