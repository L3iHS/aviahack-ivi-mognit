// Browser regression for the home/history transition and compact conditions.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { conditions, filterChips } from '../src/search.js';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const origin = process.env.UI_URL || 'http://127.0.0.1:8765';
const firstQuery = 'Французские боевики 2005 года';
const nextQuery = 'Французские комедии после 2020 года';
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
});

async function drawerFrames(opener) {
  await opener.evaluate(button => {
    window.historyFrames = new Promise(resolve => {
      button.addEventListener('click', () => {
        const frames = [];
        const clicked = performance.now();
        function sample(time) {
          const drawer = document.querySelector('.drawer[open]');
          if (drawer) {
            const panel = drawer.getBoundingClientRect();
            const close = drawer.querySelector('.close').getBoundingClientRect();
            frames.push([panel.x, panel.y, panel.right, close.x, close.y]);
          }
          if (time - clicked >= 300) resolve(frames);
          else requestAnimationFrame(sample);
        }
        requestAnimationFrame(sample);
      }, { once: true });
    });
  });
  await opener.click();
  return opener.page().evaluate(() => window.historyFrames);
}

async function check(width, height) {
  const page = await browser.newPage({ viewport: { width, height } });
  try {
    let calls = 0;
    page.on('request', request => {
      if (request.url().endsWith('/api/search')) calls += 1;
    });
    await page.goto(origin);
    const input = page.getByRole('textbox', { name: 'Поиск по всему каталогу' });
    const tags = page.locator('.condition-row li');
    async function search(query) {
      await input.fill(query);
      const pending = page.waitForResponse(response => response.url().endsWith('/api/search')
        && response.request().postDataJSON().query === query);
      await input.press('Enter');
      const answer = await (await pending).json();
      await page.locator('.lead-result h2').getByText(answer.hits[0].item.title, { exact: true }).waitFor();
      await page.evaluate(() => document.fonts.ready);
    }

    await search(firstQuery);
    assert.deepEqual(await tags.allTextContents(), ['Франция', 'Боевики', '2005']);
    await page.getByRole('button', { name: 'О запросе', exact: true }).click();
    const conditionsDialog = page.getByRole('dialog', { name: 'Как я понял запрос' });
    await conditionsDialog.getByText('Жанр · Боевики', { exact: true }).waitFor();
    await conditionsDialog.getByText('Год · 2005', { exact: true }).waitFor();
    await page.keyboard.press('Escape');
    await conditionsDialog.waitFor({ state: 'detached' });

    await search(nextQuery);
    assert.deepEqual(await tags.allTextContents(), ['Франция', 'Комедии', 'С 2021']);
    await input.focus();
    const home = page.getByRole('button', { name: 'Сеанс — на главную' });
    const slot = await home.boundingBox();
    await home.click();
    await page.getByRole('heading', { name: 'Что хочется посмотреть?' }).waitFor();
    const opener = page.getByRole('button', { name: 'История поисков' });
    assert.deepEqual(await opener.boundingBox(), slot);
    assert.equal(await page.evaluate(() => scrollY), 0);

    const frames = await drawerFrames(opener);
    assert.ok(frames.length > 1, 'The opening animation has multiple sampled frames');
    for (const frame of frames) {
      assert.deepEqual(frame, frames.at(-1), 'Drawer and close button stay put during opening');
      assert.equal(frame[2], width);
    }

    const drawer = page.getByRole('dialog', { name: 'История поисков' });
    const heading = drawer.getByRole('heading', { name: 'История поисков' });
    const close = drawer.getByRole('button', { name: 'Закрыть', exact: true });
    assert.equal(await heading.evaluate(el => el === document.activeElement), true);
    const closeChrome = () => close.evaluate(async el => {
      await Promise.all(el.getAnimations().map(animation => animation.finished));
      const css = getComputedStyle(el);
      return [css.outlineStyle, css.borderColor, css.backgroundColor];
    });
    const appearance = await closeChrome();
    await close.hover();
    assert.deepEqual(await closeChrome(), appearance);
    await page.keyboard.press('Tab');
    assert.equal(await close.evaluate(el => el.matches(':focus-visible')), true);
    await page.keyboard.press('Escape');
    await drawer.waitFor({ state: 'detached' });
    assert.equal(await opener.evaluate(el => el === document.activeElement), true);

    await opener.press('Enter');
    assert.equal(await heading.evaluate(el => el === document.activeElement), true);
    await drawer.getByRole('button', { name: 'Удалить из истории: ' + nextQuery }).press('Enter');
    const saved = drawer.getByRole('button', { name: firstQuery, exact: true });
    await page.waitForFunction(query => document.activeElement?.textContent === query, firstQuery);
    await saved.press('Enter');
    await drawer.waitFor({ state: 'detached' });
    await page.locator('.lead-result').waitFor();
    assert.deepEqual(await tags.allTextContents(), ['Франция', 'Боевики', '2005']);
    assert.equal(calls, 2, 'Restoring a saved selection needs no fresh search');

    await page.getByRole('button', { name: 'История поисков' }).click();
    await drawer.getByRole('button', { name: 'Удалить из истории: ' + firstQuery }).click();
    await drawer.getByText('Здесь появятся ваши подборки.', { exact: false }).waitFor();
    assert.equal(await heading.evaluate(el => el === document.activeElement), true);
    await close.click();
    await drawer.waitFor({ state: 'detached' });
    assert.deepEqual(await tags.allTextContents(), ['Франция', 'Боевики', '2005']);
    console.log(`${width}×${height}: home/history geometry, quiet close, focus, history restore and compact filters passed`);
  } finally { await page.close(); }
}

try {
  assert.deepEqual(filterChips({
    strict: ['Любой жанр · Комедии, Триллеры', 'Исключить жанр · Драмы', 'До 2009 года включительно'],
  }), ['Комедии или Триллеры', 'Исключить жанр · Драмы', 'По 2009']);
  assert.deepEqual(filterChips(conditions({ plan: { constraints: { year_min: 2005, year_max: 2005 } } })), ['2005']);
  await check(1440, 900);
  await check(1024, 800);
  await check(390, 844);
} finally { await browser.close(); }
