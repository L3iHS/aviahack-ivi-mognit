// Use a dialog API with the real cast index, emotion arcs and optional BGE stills.
import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium, webkit } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const browser = process.env.UI_BROWSER === 'webkit' ? await webkit.launch() : await chromium.launch({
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
  const visible = page.locator('dialog[open], .card-preview').last();
  await visible.evaluate(async el => {
    await Promise.all(el.getAnimations().map(anim => anim.finished));
    await Promise.all([...el.querySelectorAll('.poster img')].map(img => img.decode().catch(() => undefined)));
  });
  await page.screenshot({path: join(out, name + '-' + page.viewportSize().width + '.png')});
}

async function curve(container, arc) {
  const plot = container.getByRole('img', {includeHidden: true}).last();
  assert.equal(await plot.getAttribute('aria-label'), arc.description);
  const description = plot.locator('desc');
  assert.equal(await plot.getAttribute('aria-describedby'), await description.getAttribute('id'));
  assert.match(await description.textContent(), /средняя линия показывает средний тон реплик/i);
  assert.equal(await container.locator('.arc-axis-title').innerText(), 'Тон реплик');
  const labels = container.locator('.arc-y-labels > span');
  assert.deepEqual(await labels.allTextContents(), ['Позитивнее', 'Средний тон', 'Негативнее']);
  const {guideYs, labelYs} = await container.evaluate(node => {
    const guideYs = Array.from(node.querySelectorAll('.arc-guide'), line => line.getBoundingClientRect().top);
    const labelYs = Array.from(node.querySelectorAll('.arc-y-labels > span'), label => {
      const rect = label.getBoundingClientRect();
      return rect.top + rect.height / 2;
    });
    return {guideYs, labelYs};
  });
  assert.equal(guideYs.length, 3);
  assert.ok(guideYs.every((y, index) => Math.abs(y - labelYs[index]) < 2));
  const lines = plot.locator('.arc-line');
  assert.deepEqual(await lines.evaluateAll(nodes => nodes.map(n => n.classList.contains('sparse'))),
    arc.points.slice(1).map((next, i) => arc.points[i].sparse || next.sparse));
  const baseline = Number(await plot.locator('.arc-baseline').getAttribute('y1'));
  const lineYs = await lines.evaluateAll(nodes => nodes.map(n => Number(n.getAttribute('y1'))));
  lineYs.push(Number(await lines.last().getAttribute('y2')));
  assert.equal(lineYs.length, arc.points.length);
  arc.points.forEach((point, index) => {
    const difference = baseline - lineYs[index];
    if (Math.abs(point.valence_smooth) < 1e-9) assert.ok(Math.abs(difference) < 1e-6);
    else assert.equal(Math.sign(difference), Math.sign(point.valence_smooth));
  });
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
  const {width: viewportWidth} = page.viewportSize();
  if (viewportWidth >= 1440) {
    const bounds = await sheet.boundingBox();
    const expectedWidth = hit.arc ? Math.min(1200, viewportWidth * .72) : Math.min(960, viewportWidth * .55);
    assert.ok(bounds.width >= expectedWidth, 'Film details expand on wide screens');
    assert.ok(bounds.width <= viewportWidth - 32);
    assert.ok(await sheet.locator('.synopsis').evaluate(el => parseFloat(getComputedStyle(el).fontSize)) >= 17);
  }
  assert.equal(await sheet.locator('.synopsis').innerText(), hit.item.synopsis);
  assert.equal(await sheet.locator('.src').count(), hit.reasons.length);
  for (const [i, reason] of hit.reasons.entries()) {
    const url = reason.kind === 'still' ? reason.source_page : reason.url;
    const source = sheet.locator('.src').nth(i).getByRole('link', {name: reason.text, exact: true});
    if (url) assert.equal(await source.getAttribute('href'), url);
    else assert.equal(await source.count(), 0);
  }
  assert.doesNotMatch(await sheet.innerText(), /Карточка Иви|Разбор данных каталога/);
  const media = sheet.locator('.detail-media');
  assert.equal(await media.getByRole('link', {name: 'Открыть на Иви'}).getAttribute('href'), hit.item.url);
  assert.equal(await sheet.locator('.film-assistant-dock').count(), 0);
  const image = await sheet.locator('.detail-media').boundingBox();
  const heading = await sheet.locator('.detail-heading').boundingBox();
  const synopsis = await sheet.locator('.synopsis').boundingBox();
  assert.ok(heading.x >= image.x + image.width && heading.y < image.y + image.height);
  if (touch) assert.ok(synopsis.x < heading.x && synopsis.y >= image.y + image.height);
  else assert.ok(Math.abs(synopsis.x - heading.x) < 1);
  const graph = sheet.locator('.arc-graph');
  if (hit.arc) {
    await graph.waitFor();
    await curve(graph, hit.arc);
    const container = await graph.boundingBox();
    assert.ok(container.width >= (touch ? 190 : 240));
    if (touch) assert.ok(container.y <= synopsis.y + 1);
    else assert.ok(container.x >= synopsis.x + synopsis.width - 1);
  } else assert.equal(await graph.count(), 0);
  return sheet;
}

async function description(page, sheet) {
  const toggle = sheet.getByRole('button', { name: 'Описание', exact: true });
  assert.equal(await toggle.getAttribute('aria-expanded'), 'true');
  const sectionId = await toggle.getAttribute('aria-controls');
  assert.ok(sectionId);
  const heightIs = expanded => page.waitForFunction(({ id, open }) => {
    const section = document.getElementById(id);
    return section && (open ? section.offsetHeight > 8 : section.offsetHeight <= 1);
  }, { id: sectionId, open: expanded });
  await toggle.press('Space');
  assert.equal(await toggle.getAttribute('aria-expanded'), 'false');
  await heightIs(false);
  assert.equal(await sheet.locator('.arc-graph').isVisible(), true);
  await toggle.press('Enter');
  assert.equal(await toggle.getAttribute('aria-expanded'), 'true');
  await heightIs(true);
}

async function leadCurve(page, hit, touch, file) {
  const story = page.getByRole('button', { name: /^Форма сюжета/ });
  const details = page.getByRole('button', { name: 'Подробнее: ' + hit.item.title, exact: true });
  await story.scrollIntoViewIfNeeded();
  const action = await details.boundingBox();
  const chartAction = await story.boundingBox();
  assert.ok(chartAction.x + 1 >= action.x + action.width);
  assert.ok(Math.abs((chartAction.y + chartAction.height / 2) - (action.y + action.height / 2)) < 3);
  assert.match(await story.innerText(), /может раскрыть финал/i);
  const geometry = () => page.evaluate(() => ({
    scrollY, width: document.documentElement.clientWidth,
    layout: [...document.querySelectorAll('.lead-banner, .poster-grid')].map(el => {
      const { x, y, width, height } = el.getBoundingClientRect();
      return { x, y, width, height };
    }),
  }));
  const before = await geometry();
  if (touch) await story.tap(); else await story.click();
  const dialog = page.getByRole('dialog', { name: 'Форма сюжета', exact: true });
  await dialog.waitFor();
  await curve(dialog.locator('.arc-graph'), hit.arc);
  assert.deepEqual(await geometry(), before);
  await shot(page, file + '-graph-dialog');

  if (touch) await page.touchscreen.tap(6, 6); else await page.mouse.click(6, 6);
  await dialog.waitFor({ state: 'detached' });
  assert.deepEqual(await geometry(), before);
  assert.equal(await story.evaluate(el => el === document.activeElement), true);
  await story.press('Enter');
  await dialog.waitFor();
  await page.keyboard.press('Escape');
  await dialog.waitFor({ state: 'detached' });
  assert.equal(await story.evaluate(el => el === document.activeElement), true);
  assert.deepEqual(await geometry(), before);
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
      assert.equal(await page.locator('.poster-card > .arc-graph').count(), 0);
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
      await description(page, sheet);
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
    for (const [query, file] of [['Брат', 'brat'], ['1+1', 'intouchables'], ['Зелёная книга', 'green-book']]) {
      const [hit] = await search(page, query);
      await leadCurve(page, hit, touch, file);
      const sheet = await detail(page, hit, touch);
      await shot(page, file + '-lead-details');
      await page.keyboard.press('Escape');
      await sheet.waitFor({ state: 'detached' });
    }
    await search(page, 'Рыцари неба');
    assert.equal(await page.getByRole('button', { name: /^Форма сюжета/ }).count(), 0);
    if (process.env.CHECK_STILLS) {
      const [hit] = await search(page, 'фильм, где мужчина танцует в нарядном зале перед музыкантами');
      const frame = hit.reasons.find(reason => reason.kind === 'still');
      assert.equal(hit.item.title, '1+1');
      assert.ok(frame?.source_page);
      const art = page.locator('.lead-art img');
      const poster = new URL(await art.getAttribute('src'), origin);
      assert.equal(poster.origin, new URL(origin).origin);
      assert.match(poster.pathname.split('/').at(-1), /^intouchables(?:-[\w-]+)?\.jpg$/);
      await art.evaluate(img => img.decode());
      assert.equal(await page.locator('.lead-banner img[src="' + frame.image_url + '"]').count(), 0);
      if (out) {
        await page.waitForFunction(() => getComputedStyle(document.querySelector('.lead-art')).opacity === '1');
        await page.screenshot({path: join(out, `${width}x${height}-matched-still-banner.png`)});
      }
      const sheet = await detail(page, hit, touch);
      const image = sheet.locator('.still-large');
      assert.equal(await image.getAttribute('src'), frame.image_url);
      await image.scrollIntoViewIfNeeded();
      await page.waitForFunction(() => {
        const img = document.querySelector('.details-sheet .still-large');
        return img?.complete && img.naturalWidth > 0;
      });
      assert.match(await sheet.locator('figcaption + small').innerText(), /время в фильме не указано/);
      await shot(page, 'verified-still');
    }
    assert.deepEqual(errors, []);
    console.log(`${width}×${height}: graph dialogs and stable layout, film sheets, description, sources and focus passed`);
  } finally { await page.close(); }
}

try {
  await check(1920, 1080);
  await check(1440, 900);
  await check(1024, 800);
  await check(390, 844);
} finally { await browser.close(); }
