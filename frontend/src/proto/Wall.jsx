import React, { useMemo, useRef, useState } from 'react';

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(list, rand) {
  const out = [...list];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

// Posters are unique by uid, so a failed image is replaced by an unused one from the sample.
function Slot({ first, spare, style }) {
  const [poster, setPoster] = useState(first);
  if (!poster) return null;
  return <img className="wall-item" style={style} src={poster.poster_url} alt="" loading="lazy" decoding="async"
    referrerPolicy="no-referrer" onError={() => setPoster(spare.current.shift() || null)}/>;
}

// `posters` is the list from the catalog: [{ uid, title, poster_url }].
// Composition depends only on posters, seed and the count class, so typing or opening panels never reshuffles it.
export const PosterWall = React.memo(function PosterWall({ posters, seed, phone }) {
  const spare = useRef([]);
  const slots = useMemo(() => {
    const rand = rng(seed);
    const unique = [...new Map(posters.filter(p => p.uid && p.poster_url).map(p => [p.uid, p])).values()];
    const sample = shuffle(unique, rand);
    const cols = phone ? 3 : 6, rows = phone ? 4 : 3;
    const count = Math.min(phone ? 7 : 11, sample.length);
    const cells = shuffle(Array.from({ length: cols * rows }, (_, i) => i), rand).slice(0, count);
    spare.current = sample.slice(count);
    return cells.map((cell, i) => {
      const col = cell % cols, row = Math.floor(cell / cols);
      const angle = rand() * Math.PI * 2;
      const reach = 26 + rand() * 38;
      const width = phone ? 24 + rand() * 8 : 8 + rand() * 3.5;
      return {
        key: sample[i].uid, poster: sample[i],
        style: {
          left: ((col + 0.1 + rand() * 0.5) / cols) * 100 + '%',
          top: ((row + 0.05 + rand() * 0.4) / rows) * 100 + '%',
          width: width + 'vw',
          '--dx': Math.cos(angle) * reach + 'px', '--dy': Math.sin(angle) * reach + 'px',
          '--r': (rand() * 8 - 4).toFixed(1) + 'deg',
          '--t': (46 + rand() * 30).toFixed(0) + 's',
          '--w': '-' + (rand() * 60).toFixed(0) + 's',
        },
      };
    });
  }, [posters, seed, phone]);
  return <div className="wall" aria-hidden="true">{slots.map(s => <Slot key={s.key} first={s.poster} spare={spare} style={s.style}/>)}</div>;
});

// Calmer backdrop for results: a few soft outlines at the edges.
export const EdgeContours = React.memo(function EdgeContours() {
  const items = [
    { left: '-2%', top: '8%', w: '9vw', t: '70s', dx: '18px', dy: '24px' },
    { left: '-3%', top: '58%', w: '11vw', t: '86s', dx: '-14px', dy: '-20px' },
    { right: '-2%', top: '18%', w: '10vw', t: '78s', dx: '-16px', dy: '22px' },
    { right: '-3%', top: '64%', w: '8vw', t: '64s', dx: '12px', dy: '-26px' },
  ];
  return <div className="contours" aria-hidden="true">{items.map((c, i) => <span key={i} className="contour"
    style={{ left: c.left, right: c.right, top: c.top, width: c.w, '--t': c.t, '--dx': c.dx, '--dy': c.dy }}/>)}</div>;
});
