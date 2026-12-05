import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './compare.css';

const states = [
  ['landing', 'Старт'], ['results', 'Подборка'], ['quote', 'Цитата'], ['empty', 'Пусто'],
  ['history', 'История'], ['details', 'Подробности'], ['chat', 'Чат'],
];
const variants = [
  ['A', 'Вариант A', 'Кнопка «Условия» с числом и панель справа'],
  ['B', 'Вариант B', 'Главные условия строкой, остальные раскрываются на месте'],
];

function Frame({ variant, state, width, height, scale, seed }) {
  return <figure className="frame" style={{ width: width * scale, height: height * scale }}>
    <figcaption>{width} px</figcaption>
    <div className="frame-clip" style={{ width: width * scale, height: height * scale }}>
      <iframe title={`Вариант ${variant}, ${width} px`} key={state + variant}
        src={`/prototype.html?variant=${variant}&state=${state}&seed=${seed}`}
        style={{ width, height, transform: `scale(${scale})` }}/></div></figure>;
}

function Compare() {
  const [state, setState] = useState('results');
  const [scale, setScale] = useState(0.5);
  const box = useRef(null);
  const seed = useRef(20261205).current;
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setScale(Math.min(1, (entry.contentRect.width - 24) / (1440 + 390))));
    observer.observe(box.current);
    return () => observer.disconnect();
  }, []);
  return <main>
    <header className="top"><h1>Сеанс: два варианта экрана</h1>
      <div role="radiogroup" aria-label="Состояние экрана" className="states">{states.map(([id, label]) =>
        <button key={id} role="radio" aria-checked={state === id} onClick={() => setState(id)}>{label}</button>)}</div></header>
    <div ref={box} className="rows">{variants.map(([id, title, note]) => <section key={id}>
      <h2>{title}<span>{note}</span></h2>
      <div className="pair"><Frame variant={id} state={state} width={1440} height={900} scale={scale} seed={seed}/>
        <Frame variant={id} state={state} width={390} height={844} scale={scale} seed={seed}/></div>
    </section>)}</div>
    <p className="note">Подборки, рейтинги и реплика в макете демонстрационные. Окна живые: можно печатать, открывать историю, карточки и чат.</p>
  </main>;
}

createRoot(document.getElementById('root')).render(<Compare/>);
