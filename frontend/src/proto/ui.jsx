import React, { useEffect, useRef, useState } from 'react';

const stroke = { fill: 'none', stroke: 'currentColor', strokeWidth: 1.7, strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true };
export const Icon = {
  search: p => <svg width="18" height="18" viewBox="0 0 24 24" {...stroke} {...p}><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/></svg>,
  history: p => <svg width="18" height="18" viewBox="0 0 24 24" {...stroke} {...p}><path d="M3.5 12a8.5 8.5 0 1 0 2.5-6M3.5 4v4.5H8M12 7.5V12l3 2"/></svg>,
  chat: p => <svg width="18" height="18" viewBox="0 0 24 24" {...stroke} {...p}><path d="M5 18.5V22l4.8-3.5H18a3 3 0 0 0 3-3v-9a3 3 0 0 0-3-3H6a3 3 0 0 0-3 3v9a3 3 0 0 0 2 3Z"/><path d="M7.5 9h9m-9 4h6"/></svg>,
  sliders: p => <svg width="18" height="18" viewBox="0 0 24 24" {...stroke} {...p}><path d="M4 7h9m4 0h3M4 17h3m4 0h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/></svg>,
  repeat: p => <svg width="20" height="20" viewBox="0 0 24 24" {...stroke} {...p}><path d="M4 12a8 8 0 0 1 14-5.3L20 9M20 4v5h-5M20 12a8 8 0 0 1-14 5.3L4 15M4 20v-5h5"/></svg>,
  trash: p => <svg width="20" height="20" viewBox="0 0 24 24" {...stroke} {...p}><path d="M4 7h16M10 7V4h4v3M6 7l1 13h10l1-13M10 11v6m4-6v6"/></svg>,
  close: p => <svg width="20" height="20" viewBox="0 0 24 24" {...stroke} {...p}><path d="m6 6 12 12M18 6 6 18"/></svg>,
  send: p => <svg width="20" height="20" viewBox="0 0 24 24" {...stroke} {...p}><path d="M12 19V5m0 0-6 6m6-6 6 6"/></svg>,
  chevron: p => <svg width="16" height="16" viewBox="0 0 24 24" {...stroke} {...p}><path d="m6 9 6 6 6-6"/></svg>,
  play: p => <svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true" {...p}><path d="M3 1.5v11l9.5-5.5z"/></svg>,
};

export function useIsPhone() {
  const query = '(max-width: 700px)';
  const [phone, setPhone] = useState(() => matchMedia(query).matches);
  useEffect(() => {
    const media = matchMedia(query);
    const sync = () => setPhone(media.matches);
    media.addEventListener('change', sync);
    return () => media.removeEventListener('change', sync);
  }, []);
  return phone;
}

export function safeUrl(value) {
  try {
    const url = new URL(value);
    return url.protocol === 'https:' && /(^|\.)ivi\.ru$/i.test(url.hostname) && !url.username ? url.href : null;
  } catch { return null; }
}

// Native modal dialog: Escape closes it, focus returns to the button that opened it.
export function Sheet({ label, title, onClose, opener, children, footer, className = '' }) {
  const ref = useRef(null);
  useEffect(() => {
    const dialog = ref.current;
    dialog.showModal();
    document.body.classList.add('lock');
    return () => {
      dialog.close();
      document.body.classList.remove('lock');
      if (opener?.isConnected) opener.focus({ preventScroll: true });
    };
  }, []);
  return <dialog ref={ref} className={'sheet ' + className} aria-label={label}
    onCancel={e => { e.preventDefault(); onClose(); }} onClick={e => { if (e.target === ref.current) onClose(); }}>
    <div className="sheet-top"><h2 className="sheet-title">{title}</h2>
      <button className="icon-btn close" data-tip="Закрыть" aria-label="Закрыть" onClick={onClose}><Icon.close/></button></div>
    <div className="sheet-body">{children}</div>
    {footer && <div className="sheet-foot">{footer}</div>}
  </dialog>;
}

export function Poster({ item, className = '' }) {
  const [failed, setFailed] = useState(false);
  return <span className={'poster ' + className}>
    <span className="poster-fallback" aria-hidden="true">{item.title}</span>
    {item.poster && !failed && <img src={item.poster} alt="" loading="lazy" referrerPolicy="no-referrer" onError={() => setFailed(true)}/>}
  </span>;
}

export function metaParts(item) {
  const years = item.year_to && item.year_from && item.year_to !== item.year_from ? item.year_from + '–' + item.year_to : item.year_from;
  return [years, { movie: 'Фильм', series: 'Сериал' }[item.kind], item.country, item.age != null && item.age + '+'].filter(Boolean);
}

export const fmtRating = value => String(value).replace('.', ',');
