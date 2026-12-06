// Run with UI_URL pointing to the React app and a dialog API that supports context.selected_uid.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
});

async function check(width, height) {
  const page = await browser.newPage({ viewport: { width, height }, reducedMotion: 'reduce' });
  try {
    await page.goto(process.env.UI_URL || 'http://127.0.0.1:8765');
    async function send(input, query) {
      await input.fill(query);
      const reply = page.waitForResponse(r => r.url().endsWith('/api/search') && r.request().postDataJSON().query === query);
      await input.press('Enter');
      const response = await reply;
      assert.equal(response.status(), 200);
      return { request: response.request().postDataJSON(), data: await response.json() };
    }
    const input = page.getByRole('textbox', { name: 'Поиск по всему каталогу' });
    const cards = page.locator('.movie-result');
    let selection;
    for (const [query, count] of [['Рыцари неба', 1], ['Хочу посмотреть «Мастера и Маргариту».', 2], ['Топ 3 французских комедий', 3]]) {
      selection = await send(input, query);
      const hits = selection.data.hits;
      assert.equal(hits.length, count);
      await cards.nth(count - 1).waitFor();
      assert.equal(await page.locator('.lead-result h2').textContent(), hits[0].item.title);
      assert.deepEqual(await page.locator('.poster-grid h2').allTextContents(), hits.slice(1).map(h => h.item.title));
      assert.equal(await page.locator('.lead-banner').evaluate(e => e.getBoundingClientRect().width), width);
      assert.equal(await page.locator('.result-header').evaluate(e => getComputedStyle(e).position), 'relative');
      const art = page.locator('.lead-art img');
      if (await art.count()) {
        const src = new URL(await art.getAttribute('src'), process.env.UI_URL || 'http://127.0.0.1:8765');
        const artwork = { 'm:573916': /^sky(?:-[\w-]+)?\.jpg$/, 'm:109726': /^intouchables(?:-[\w-]+)?\.jpg$/ }[hits[0].item.uid];
        if (artwork) assert.match(src.pathname.split('/').at(-1), artwork);
        else assert.equal(src.href, new URL(hits[0].item.poster).href);
      }
    }
    selection = await send(input, 'Французские комедии');
    const pageSize = selection.data.hits.length;
    await cards.nth(pageSize - 1).waitFor();
    await input.focus();
    if (width < 640) {
      const field = await page.locator('.compact-search').boundingBox();
      const heading = await page.locator('.result-header h1').boundingBox();
      assert.ok(field.y >= heading.y + heading.height);
      assert.ok(field.x >= 0 && field.x + field.width <= width);
    }
    await input.press('Escape');
    if (width > 640) {
      await page.locator('.poster-box').first().hover();
      const preview = page.locator('.card-preview');
      await preview.waitFor();
      const box = await preview.boundingBox();
      assert.ok(box.x >= 0 && box.x + box.width <= width);
      await page.keyboard.press('Escape');
      await preview.waitFor({state: 'detached'});
    }
    const pager = page.getByRole('button', { name: 'Показать ещё' });
    const next = page.waitForResponse(r => r.url().endsWith('/api/search') && r.request().postDataJSON().cursor);
    await pager.focus();
    await pager.press('Enter');
    const pageTwo = await (await next).json();
    const item = pageTwo.hits[0].item;
    await cards.nth(pageSize).waitFor();
    await cards.nth(pageSize).press('Enter');
    const details = page.getByRole('dialog', { name: 'Почему подходит' });
    const about = details.locator('.film-assistant');
    await about.click();
    const filmQuestion = details.locator('#filmReply');
    const question = await send(filmQuestion, 'О чём фильм?');
    assert.equal(question.request.context.selected_uid, item.uid);
    assert.deepEqual(question.request.context, { ...selection.data.context, refine: true, selected_uid: item.uid });
    assert.equal(question.request.conversation_id, selection.request.conversation_id);
    assert.equal(question.data.selection_unchanged, true);
    assert.ok(question.data.message.includes(item.title), 'Ответ об указанной работе из второй страницы');
    await details.locator('.talk-answer p').filter({ hasText: item.title }).last().waitFor();
    await filmQuestion.press('Escape');
    await page.waitForFunction(() => document.activeElement?.classList.contains('film-assistant'));
    assert.equal(await details.isVisible(), true);
    await page.keyboard.press('Escape');
    await page.waitForFunction(index => document.querySelectorAll('.movie-result')[index] === document.activeElement, pageSize);
    const history = () => page.evaluate(() => JSON.parse(localStorage.getItem('seans.search.v1'))[0]);
    const entry = await history();
    assert.equal(entry.response.next_cursor, pageTwo.next_cursor);
    assert.equal(entry.discussion.at(-1).scope.uid, item.uid);
    await page.getByRole('button', { name: 'Обсудить подборку' }).click();
    const general = await send(page.locator('#agentReply'), 'Сравни первые два фильма');
    assert.equal(general.request.context.selected_uid, undefined);
    assert.equal(general.data.selection_unchanged, true);
    assert.deepEqual((await history()).response, entry.response);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    console.log(`${width}×${height}: live 1/2/3-hit layouts, new search, card #${pageSize + 1} question by UID, focus and cursor retention passed`);
  } finally { await page.close(); }
}

try {
  await check(1440, 900);
  await check(390, 844);
} finally { await browser.close(); }
