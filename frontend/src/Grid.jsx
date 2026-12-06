import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { PosterCard } from './Cards';

const MAX_PAGE_SIZE = 50;

export function useGridLayout() {
  const probe = useRef(null);
  const [layout, setLayout] = useState({ first: 3, next: 6, eager: 2, margin: 320 });
  useLayoutEffect(() => {
    function measure() {
      const grid = probe.current;
      if (!grid) return;
      const style = getComputedStyle(grid);
      const columns = style.gridTemplateColumns.split(' ').filter(track => parseFloat(track) > 0).length;
      const pitch = grid.firstElementChild.getBoundingClientRect().height + parseFloat(style.rowGap);
      if (!columns || !pitch) return;
      const height = document.documentElement.clientHeight;
      const visibleRows = Math.max(1, Math.ceil((height - grid.getBoundingClientRect().top) / pitch));
      const eager = columns * (visibleRows + 1);
      const first = Math.min(MAX_PAGE_SIZE, 1 + eager);
      const next = Math.min(MAX_PAGE_SIZE, columns * Math.max(2, Math.ceil(height / pitch)));
      const margin = Math.round(Math.max(240, Math.min(600, height * .45)));
      setLayout(old => old.first === first && old.next === next && old.eager === eager && old.margin === margin ? old : { first, next, eager, margin });
    }
    measure();
    const observer = window.ResizeObserver && new ResizeObserver(measure);
    observer?.observe(probe.current.firstElementChild);
    window.addEventListener('resize', measure);
    return () => { observer?.disconnect(); window.removeEventListener('resize', measure); };
  }, []);
  return { probe, ...layout };
}

export function GridProbe({ probe }) {
  return <div ref={probe} className="grid-probe edge" aria-hidden="true"><span className="poster"/></div>;
}

export function PosterGrid({ hits, open, eagerCount }) {
  const grid = useRef(null);
  const observer = useRef(null);
  const registered = useRef(0);

  useLayoutEffect(() => {
    if (!window.IntersectionObserver) return;
    observer.current = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        observer.current?.unobserve(entry.target);
        if (entry.boundingClientRect.top >= 0 && !entry.target.matches(':focus-within') &&
            !matchMedia('(prefers-reduced-motion: reduce)').matches) {
          entry.target.classList.add('poster-entering');
        }
      }
    });
    return () => { observer.current.disconnect(); observer.current = null; registered.current = 0; };
  }, []);

  useLayoutEffect(() => {
    const cards = grid.current.children;
    for (let i = registered.current; i < cards.length; i++) {
      if (cards[i].getBoundingClientRect().top >= document.documentElement.clientHeight) observer.current?.observe(cards[i]);
    }
    registered.current = cards.length;
  }, [hits.length]);

  useEffect(() => {
    const node = grid.current;
    const finish = event => {
      if (event.animationName === 'poster-enter') event.target.classList.remove('poster-entering');
    };
    node.addEventListener('animationend', finish);
    node.addEventListener('animationcancel', finish);
    return () => { node.removeEventListener('animationend', finish); node.removeEventListener('animationcancel', finish); };
  }, []);

  return <section ref={grid} className="poster-grid edge" aria-label="Остальные рекомендации">
    {hits.map((hit, i) => <PosterCard key={hit.item.uid} hit={hit} open={open} eager={i < eagerCount}/>)}
  </section>;
}
