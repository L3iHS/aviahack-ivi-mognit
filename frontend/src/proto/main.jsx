import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import Screen from './Screen';
import { cardAnswer, demoSearch, EXAMPLES, POSTERS, QUERIES, seedHistory } from './demo-data';
import './proto.css';

const params = new URLSearchParams(location.search);
const variant = params.get('variant') === 'B' ? 'B' : 'A';
const state = params.get('state') || 'landing';
const seed = Number(params.get('seed')) || Math.floor(Math.random() * 2 ** 31);

const scripts = {
  landing: async () => {},
  results: async s => { await s.search(QUERIES.light); },
  quote: async s => { await s.search(QUERIES.doctors); },
  empty: async s => { await s.search(QUERIES.empty); },
  history: async s => { s.history(); },
  details: async s => { await s.search(QUERIES.doctors); s.details(0); },
  chat: async s => { await s.search(QUERIES.light); await s.refine(QUERIES.refine); },
};

function Root() {
  const ref = useRef(null);
  const [history, setHistory] = useState(null);
  useEffect(() => { seedHistory().then(setHistory); }, []);
  useEffect(() => { if (history) scripts[state]?.(ref.current); }, [history]);
  if (!history) return null;
  return <Screen ref={ref} variant={variant} posters={POSTERS} examples={EXAMPLES} search={demoSearch}
    answerAbout={cardAnswer} initialHistory={history} seed={seed}/>;
}

createRoot(document.getElementById('root')).render(<Root/>);
