import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true, ignoreDefaultArgs: ['--hide-scrollbars'],
  args: ['--disable-features=OverlayScrollbar,FluentOverlayScrollbar'],
});

try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
  const classicTrack = 'html::-webkit-scrollbar { width: 16px; }';
  await page.setContent('<!doctype html><style>' + classicTrack + '</style><main style="height:200vh"></main>');
  assert.equal(await page.evaluate(() => innerWidth - document.documentElement.clientWidth), 16);
  await page.goto(process.env.UI_URL || 'http://127.0.0.1:8765');
  await page.addStyleTag({ content: classicTrack });
  const search = page.getByRole('textbox', { name: 'Поиск по всему каталогу' });
  await search.fill('Французские комедии');
  await search.press('Enter');
  const poster = page.locator('.poster-button').first();
  await poster.waitFor();
  await page.evaluate(() => document.fonts.ready);
  await page.mouse.wheel(0, 330);
  await page.waitForFunction(() => window.scrollY > 200);

  const geometry = () => poster.evaluate(el => {
    const root = document.documentElement;
    const { x, width } = el.getBoundingClientRect();
    return { gutter: innerWidth - root.clientWidth, scroll: scrollY, x, width };
  });
  async function check(trigger, title, pointer = false) {
    await trigger.scrollIntoViewIfNeeded();
    const before = await geometry();
    assert.equal(before.gutter, 0);
    if (pointer) await trigger.click();
    else await trigger.press('Enter');
    const dialog = page.getByRole('dialog', { name: title, exact: true });
    const heading = dialog.getByRole('heading', { name: title, exact: true });
    assert.equal(await heading.evaluate(el => el === document.activeElement), true);
    assert.deepEqual(await geometry(), before);
    const close = dialog.getByRole('button', { name: 'Закрыть', exact: true });
    const restingFill = await close.evaluate(el => getComputedStyle(el).backgroundColor);
    await page.keyboard.press('Tab');
    assert.equal(await close.evaluate(el => el.matches(':focus-visible')), true);
    assert.equal(await close.evaluate(el => getComputedStyle(el).outlineStyle), 'none');
    assert.notEqual(await close.evaluate(el => getComputedStyle(el).backgroundColor), restingFill);
    await page.keyboard.press('Escape');
    await dialog.waitFor({ state: 'detached' });
    assert.equal(await trigger.evaluate(el => el === document.activeElement), true);
    assert.deepEqual(await geometry(), before);
  }
  await check(poster, 'Почему подходит', true);
  await check(page.getByRole('button', { name: 'История поисков' }), 'История поисков');
  await check(page.getByRole('button', { name: 'Как я понял запрос' }), 'Как я понял запрос');
  console.log('Классическая полоса 16 px. Геометрия и фокус сохранены в подробностях, истории и условиях.');
} finally { await browser.close(); }
