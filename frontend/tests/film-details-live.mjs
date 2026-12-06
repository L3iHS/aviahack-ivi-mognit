// Use a dialog API with the real cast index, emotion arcs and optional BGE stills.
import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true,
});
const origin = process.env.UI_URL || 'http://127.0.0.1:8765';
const out = process.env.UI_SCREENSHOTS;
if (out) await mkdir(out, { recursive: true });

async function search(page, query) {
  const field = page.getByRole('textbox', { name: 'Поиск по всему каталогу' });
  await field.fill(query);
  const pending = page.waitForResponse(r => r.url().endsWith('/api/search') && r.request().postDataJSON().query === query);
  await field.press('Enter');
  const response = await pending;
  assert.equal(response.status(), 200);
  return (await response.json()).hits;
}

async function shot(page, name) {
  if (!out) return;
  const visible = page.locator('.details-sheet[open], .card-preview').last();
  await visible.evaluate(async el => {
    await Promise.all(el.getAnimations().map(anim => anim.finished));
    await Promise.all([...el.querySelectorAll('.poster img')].map(img => img.decode().catch(() => undefined)));
  });
  await page.screenshot({path: join(out, name + '-' + page.viewportSize().width + '.png')});
}

async function curve(container, arc) {
  assert.equal(await container.getByRole('img', {includeHidden: true}).last().getAttribute('aria-label'), arc.description);
  const lines = container.locator('.arc-line');
  assert.deepEqual(await lines.evaluateAll(nodes => nodes.map(n => n.classList.contains('sparse'))),
    arc.points.slice(1).map((next, i) => arc.points[i].sparse || next.sparse));
}

async function preview(page, title, arc) {
  const poster = page.getByRole('button', { name: 'Подробнее: ' + title, exact: true }).locator('.poster-box');
  await poster.hover();
  const panel = page.locator('.card-preview');
  await panel.waitFor();
  await panel.evaluate(async el => { await Promise.all(el.getAnimations({subtree: true}).map(a => a.finished)); });
  const bounds = await panel.boundingBox();
  const {width, height} = page.viewportSize();
  assert.ok(bounds.x >= 0 && bounds.y >= 0 && bounds.x + bounds.width <= width + 1 && bounds.y + bounds.height <= height + 1);
  const assistant = await page.locator('.discuss').boundingBox();
  assert.ok(!assistant || bounds.x + bounds.width <= assistant.x || bounds.y + bounds.height <= assistant.y);
  if (arc) {
    const graph = panel.locator('.preview-copy .arc-preview');
    await curve(graph, arc);
    const plot = await graph.locator('svg').boundingBox();
    const reason = await panel.locator('.preview-reason').boundingBox();
    const image = await panel.locator('.preview-media').boundingBox();
    assert.ok(plot.x >= image.x + image.width && plot.y >= reason.y + reason.height && plot.width > 150 && plot.height > 55);
  } else {
    assert.equal(await panel.locator('.arc-preview').count(), 0);
  }
}

async function detail(page, hit, touch) {
  const opener = page.getByRole('button', { name: 'Подробнее: ' + hit.item.title, exact: true });
  if (touch) await opener.tap();
  else { await opener.focus(); await opener.press('Enter'); }
  const sheet = page.getByRole('dialog', { name: 'Почему подходит' });
  await sheet.waitFor();
  await sheet.evaluate(el => Promise.all(el.getAnimations().map(animation => animation.finished)));
  assert.equal(await sheet.locator('.synopsis').innerText(), hit.item.synopsis);
  assert.equal(await sheet.locator('.src').count(), hit.reasons.length);
  for (const [i, reason] of hit.reasons.entries()) {
    const url = reason.kind === 'still' ? reason.source_page : reason.url;
    const source = sheet.locator('.src').nth(i).getByRole('link', {name: reason.text, exact: true});
    if (url) assert.equal(await source.getAttribute('href'), url);
    else assert.equal(await source.count(), 0);
  }
  assert.doesNotMatch(await sheet.innerText(), /Карточка Иви|Разбор данных каталога/);
  assert.equal(await sheet.locator('.detail-content + .film-assistant-dock .ivi-link').getAttribute('href'), hit.item.url);
  const image = await sheet.locator('.detail-media').boundingBox();
  const heading = await sheet.locator('.detail-heading').boundingBox();
  const synopsis = await sheet.locator('.synopsis').boundingBox();
  assert.ok(heading.x >= image.x + image.width && heading.y < image.y + image.height);
  if (touch) assert.ok(synopsis.x < heading.x && synopsis.y >= image.y + image.height);
  else assert.ok(Math.abs(synopsis.x - heading.x) < 1);
  const toggle = sheet.getByRole('button', { name: /Форма сюжета/ });
  if (!hit.arc) assert.equal(await toggle.count(), 0);
  else assert.equal(await toggle.getAttribute('aria-expanded'), 'false');
  return sheet;
}

async function check(width, height) {
  const touch = width < 600;
  const page = await browser.newPage({viewport: {width, height}, isMobile: touch, hasTouch: touch});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(origin);
  try {
    for (const [query, title, file] of [['Фильмы с Сергеем Бодровым', 'Брат', 'brat'], ['Французские комедии', '1+1', 'intouchables']]) {
      const hits = await search(page, query);
      const hit = hits.find(h => h.item.title === title);
      assert.ok(hit?.arc?.points.length > 1);
      assert.equal(await page.locator('.poster-card > .arc-disclosure').count(), 0);
      if (!touch) {
        await preview(page, title, hit.arc);
        await shot(page, file + '-preview');
        await page.keyboard.press('Escape');
      }
      const sheet = await detail(page, hit, touch);
      if (!touch && file === 'brat') {
        const actor = sheet.getByRole('link', {name: hit.reasons.find(r => r.kind === 'actor').text});
        const underline = () => actor.evaluate(e => getComputedStyle(e).textDecorationLine);
        await page.mouse.move(0, 0);
        assert.equal(await underline(), 'none');
        await actor.hover();
        assert.equal(await underline(), 'underline');
        await page.mouse.move(0, 0);
        await page.keyboard.press('Tab');
        await actor.focus();
        assert.equal(await underline(), 'underline');
        await actor.blur();
      }
      await shot(page, file + '-details');
      const toggle = sheet.getByRole('button', {name: /Форма сюжета/});
      if (touch) await toggle.tap(); else { await toggle.focus(); await toggle.press('Space'); }
      const graph = sheet.locator('.arc-graph');
      await graph.waitFor();
      await curve(graph, hit.arc);
      await shot(page, file + '-curve');
      await page.keyboard.press('Escape');
      assert.equal(await page.getByRole('button', {name: 'Подробнее: ' + title, exact: true}).evaluate(e => e === document.activeElement), true);
      if (!touch && file === 'intouchables') {
        const columns = await page.locator('.poster-grid').evaluate(e => getComputedStyle(e).gridTemplateColumns.split(' ').length);
        const edge = hits[columns];
        await preview(page, edge.item.title, edge.arc);
        await page.keyboard.press('Escape');
      }
      const plain = hits.find(h => !h.arc);
      if (!touch && hit !== hits[1]) { await preview(page, hits[1].item.title, hits[1].arc); await page.keyboard.press('Escape'); }
      await detail(page, plain, touch);
      await page.keyboard.press('Escape');
    }
    if (process.env.CHECK_STILLS) {
      const [hit] = await search(page, 'фильм, где мужчина танцует в нарядном зале перед музыкантами');
      const frame = hit.reasons.find(reason => reason.kind === 'still');
      assert.equal(hit.item.title, '1+1');
      assert.ok(frame?.source_page);
      const sheet = await detail(page, hit, touch);
      const image = sheet.locator('.still-large');
      assert.equal(await image.getAttribute('src'), frame.image_url);
      await image.evaluate(img => img.decode());
      assert.match(await sheet.locator('figcaption + small').innerText(), /время в фильме не указано/);
      await shot(page, 'verified-still');
    }
    assert.deepEqual(errors, []);
    console.log(`${width}×${height}: live curves, film sheets, source URLs and focus passed`);
  } finally { await page.close(); }
}

try {
  await check(1440, 900);
  await check(1024, 800);
  await check(390, 844);
} finally { await browser.close(); }
