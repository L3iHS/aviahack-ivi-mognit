// Run against a React build backed by the real dialog API, e.g. UI_URL=http://127.0.0.1:8765.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { randomUUID } from 'node:crypto';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
});
const origin = process.env.UI_URL || 'http://127.0.0.1:8765';
const query = 'Французские комедии';
const search = request => request.url().endsWith('/api/search');
const waitCursor = page => page.waitForResponse(r => search(r.request()) && r.request().postDataJSON().cursor);
const saved = page => page.evaluate(() => JSON.parse(localStorage.getItem('seans.search.v1'))[0]);
const waitCards = (page, count) => page.waitForFunction(n => document.querySelectorAll('.movie-result').length >= n, count);
const frame = page => page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));

async function start(page) {
  const request = page.waitForResponse(r => search(r.request()) && !r.request().postDataJSON().cursor);
  const input = page.getByRole('textbox', { name: 'Поиск по всему каталогу' });
  await input.fill(query);
  await input.press('Enter');
  return request;
}

async function grid(width, height) {
  const phone = width < 761;
  const page = await browser.newPage({ viewport: { width, height }, hasTouch: phone, reducedMotion: phone ? 'reduce' : 'no-preference' });
  const calls = [], imageRequests = new Set();
  page.on('request', r => {
    if (search(r)) calls.push(r.postDataJSON());
    if (r.resourceType() === 'image') imageRequests.add(r.url());
  });
  await page.addInitScript(() => {
    window.posterEntrances = [];
    document.addEventListener('animationstart', e => {
      if (e.animationName === 'poster-enter') window.posterEntrances.push(e.target.querySelector('h2').textContent);
    });
  });
  try {
    await page.goto(origin);
    const first = await (await start(page)).json();
    await waitCards(page, first.hits.length);
    await frame(page);
    const geometry = await page.locator('.poster-grid').evaluate(grid => {
      const cards = [...grid.children];
      const visible = cards.filter(el => el.getBoundingClientRect().top < innerHeight);
      const imgs = visible.map(el => el.querySelector('img')).filter(Boolean);
      return {
        columns: getComputedStyle(grid).gridTemplateColumns.split(' ').length, visible: visible.length,
        eager: imgs.filter(img => img.loading === 'eager').map(img => img.src),
        firstBelow: cards[visible.length]?.querySelector('h2').textContent,
      };
    });
    assert.equal(calls.length, 1);
    assert.ok(geometry.visible >= geometry.columns);
    assert.ok(first.hits.length >= 1 + geometry.visible + geometry.columns);
    assert.equal(geometry.eager.length, geometry.visible);
    for (const url of geometry.eager) assert.ok(imageRequests.has(url), 'Видимый постер запрошен до прокрутки');
    assert.deepEqual(await page.evaluate(() => window.posterEntrances), []);

    if (!phone) await page.getByRole('button', { name: 'Обсудить подборку' }).click();
    const focused = await page.evaluateHandle(() => document.activeElement);
    const network = waitCursor(page);
    const scroll = await page.evaluate(() => {
      const end = document.querySelector('.more-results');
      window.scrollBy(0, end.getBoundingClientRect().top - innerHeight - 80);
      return { y: scrollY, ahead: end.getBoundingClientRect().top - innerHeight };
    });
    assert.ok(scroll.ahead > 0, 'Кнопка продолжения ещё ниже экрана');
    const reply = await network;
    const second = await reply.json();
    assert.equal(reply.request().postDataJSON().cursor, first.next_cursor);
    assert.equal(second.trace_id, first.trace_id);
    const uids = [...first.hits, ...second.hits].map(hit => hit.item.uid);
    await waitCards(page, uids.length);
    assert.deepEqual((await saved(page)).response.hits.map(hit => hit.item.uid), uids);
    assert.equal(calls.length, 2);
    assert.equal(await page.evaluate(el => document.activeElement === el, focused), true);
    assert.ok(Math.abs((await page.evaluate(() => scrollY)) - scroll.y) < 2);
    if (!phone) {
      await page.waitForFunction(title => window.posterEntrances.includes(title), geometry.firstBelow);
      await page.evaluate(() => scrollTo(0, 0));
      await frame(page);
      await page.evaluate(y => scrollTo(0, y), scroll.y);
      await frame(page);
      assert.equal(await page.evaluate(title => window.posterEntrances.filter(x => x === title).length, geometry.firstBelow), 1);
    } else assert.deepEqual(await page.evaluate(() => window.posterEntrances), []);
    console.log(`${width}×${height}: k=${calls[0].k}, ${geometry.columns} columns, ${geometry.eager.length} visible images requested immediately, ${second.hits.length} prefetched before the end`);
  } finally { await page.close(); }
}

async function resizeAndRestore() {
  const page = await browser.newPage({viewport: {width: 390, height: 844}});
  const calls = [];
  page.on('request', r => { if (search(r)) calls.push(r.postDataJSON()); });
  try {
    await page.goto(origin);
    // Keep the first real HTTP response in flight while the viewport changes.
    let release, started;
    const gate = new Promise(resolve => { release = resolve; });
    const inFlight = new Promise(resolve => { started = resolve; });
    await page.route('**/api/search', async route => {
      const response = await route.fetch();
      if (!route.request().postDataJSON().cursor) { started(); await gate; }
      await route.fulfill({response});
    });
    const firstResponse = start(page);
    await inFlight;
    await page.setViewportSize({width: 1440, height: 900});
    const next = waitCursor(page);
    release();
    const initial = await (await firstResponse).json();
    const larger = await (await next).json();
    await waitCards(page, initial.hits.length + larger.hits.length);
    assert.equal(calls[1].cursor, initial.next_cursor);
    assert.ok(calls[1].k > calls[0].k);
    assert.equal(larger.trace_id, initial.trace_id);
    await page.unroute('**/api/search');

    // A v1 snapshot created with the historical three-item page and a real server cursor.
    const conversation = randomUUID().replaceAll('-', '');
    const response = await (await page.request.post(origin + '/api/search', {data: {query, k: 3, conversation_id: conversation}})).json();
    await page.evaluate(entry => localStorage.setItem('seans.search.v1', JSON.stringify([entry])),
      {id: 'legacy-grid', query, conversation, response});
    calls.length = 0;
    await page.reload();
    await page.getByRole('button', {name:'История поисков'}).click();
    await page.getByRole('button', {name:query, exact:true}).click();
    await waitCards(page, 3);
    await frame(page);
    assert.equal(calls.length, 0, 'Открытие старого снимка обходится без сети');
    await page.getByRole('button', {name:'Как я понял запрос'}).click();
    await page.setViewportSize({width: 1500, height: 980});
    await frame(page);
    assert.equal(calls.length, 0, 'Модальная панель останавливает автоподгрузку');
    await page.keyboard.press('Escape');
    await frame(page);
    const continued = waitCursor(page);
    await page.mouse.wheel(0, 100);
    const data = await (await continued).json();
    await waitCards(page, 3 + data.hits.length);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].cursor, response.next_cursor);
    assert.equal(calls[0].conversation_id, conversation);
    assert.deepEqual((await saved(page)).response.hits.map(hit => hit.item.uid), [...response.hits, ...data.hits].map(hit => hit.item.uid));
    console.log('In-flight resize, offline legacy restore, modal pause and continuation of original cursor passed');
  } finally { await page.close(); }
}

try {
  await grid(1440, 900);
  await grid(390, 844);
  await resizeAndRestore();
} finally { await browser.close(); }
