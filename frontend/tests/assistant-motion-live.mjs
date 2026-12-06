import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true });

async function openComposer(page, trigger, id, reducedMotion, phone) {
  await trigger.evaluate((button, id) => {
    window.composerFrames = new Promise(resolve => {
      button.addEventListener('click', () => {
        const origin = button.getBoundingClientRect().toJSON();
        const frames = [];
        const start = performance.now();
        function sample(time) {
          const chat = document.getElementById(id);
          if (chat) {
            const circle = chat.querySelector('.talk-send').getBoundingClientRect();
            frames.push({
              x: circle.x, y: circle.y, width: circle.width, height: circle.height,
              left: chat.querySelector('.talk-field').getBoundingClientRect().left,
              face: Number(getComputedStyle(chat.querySelector('.assistant-face')).opacity),
              arrow: Number(getComputedStyle(chat.querySelector('.assistant-arrow')).opacity),
            });
          }
          if (time - start >= 420) resolve({ origin, frames });
          else requestAnimationFrame(sample);
        }
        requestAnimationFrame(sample);
      }, { once: true });
    });
  }, id);
  if (reducedMotion) await trigger.press('Enter');
  else if (phone) await trigger.tap();
  else await trigger.click();
  const { origin, frames } = await page.evaluate(() => window.composerFrames);
  assert.ok(frames.length > 1, 'Должны быть кадры открытого чата');
  for (const frame of frames) {
    for (const key of ['x', 'y', 'width', 'height']) {
      assert.ok(Math.abs(frame[key] - origin[key]) < 1, 'Круг сохраняет ' + key);
    }
  }
  const final = frames.at(-1);
  assert.equal(final.face, 0);
  assert.equal(final.arrow, 1);
  if (reducedMotion) {
    assert.ok(frames.every(frame => Math.abs(frame.left - final.left) < 1 && frame.arrow === 1 && frame.face === 0));
  } else {
    assert.ok(frames.some(frame => frame.left > final.left + 20), 'Поле раскрывается справа налево');
    assert.ok(frames.some(frame => frame.face > 0 && frame.arrow < 1), 'Робот виден в начале превращения');
  }
  const chat = page.locator('#' + id);
  const input = chat.getByRole('textbox');
  assert.equal(await input.evaluate(el => el === document.activeElement), true);
  assert.equal(await trigger.isVisible(), false);
  const pane = await chat.locator('.thread-panel').boundingBox();
  const form = await chat.locator('.talk-form').boundingBox();
  assert.ok(pane.y + pane.height <= form.y);
  return { chat, input };
}

async function check(width, height) {
  const phone = width === 390;
  const page = await browser.newPage({ viewport: { width, height }, isMobile: phone, hasTouch: phone });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  try {
    await page.goto(process.env.UI_URL || 'http://127.0.0.1:8765');
    const catalog = page.getByRole('textbox', { name: 'Поиск по всему каталогу' });
    await catalog.fill('Фильмы с Сергеем Бодровым');
    const search = page.waitForResponse(r => r.url().endsWith('/api/search'));
    await catalog.press('Enter');
    const selection = await (await search).json();
    const card = page.locator('.movie-result').nth(1);
    await card.waitFor();
    for (const reduced of [false, true]) {
      await page.emulateMedia({ reducedMotion: reduced ? 'reduce' : 'no-preference' });
      for (const film of [false, true]) {
        if (film) {
          await card.press('Enter');
          await page.locator('.details-sheet').evaluate(el => Promise.all(el.getAnimations().map(anim => anim.finished)));
        }
        const trigger = page.locator(film ? '.film-assistant' : '.discuss');
        const { chat, input } = await openComposer(page, trigger, film ? 'film-discussion' : 'discussion', reduced, phone);
        assert.equal(await chat.evaluate(el => el.matches('dialog:modal')), phone && !film);
        if (film) {
          const link = await page.locator('.film-assistant-dock .ivi-link').boundingBox();
          const form = await chat.locator('.talk-form').boundingBox();
          assert.ok(link.x + link.width < form.x, 'Поле и ссылка Иви не перекрываются');
        }
        if (!reduced) {
          const send = chat.getByRole('button', { name: 'Отправить агенту' });
          assert.equal(await send.isDisabled(), true);
          await input.fill(film ? 'О чём фильм?' : 'Сравни первые два фильма');
          const answer = page.waitForResponse(r => r.url().endsWith('/api/search') && r.request().postDataJSON().context?.refine);
          if (film) {
            await input.press('Tab');
            assert.equal(await send.evaluate(el => el === document.activeElement), true);
            await page.keyboard.press('Enter');
          } else await send.click();
          const response = await answer;
          assert.equal(response.status(), 200);
          const request = response.request().postDataJSON();
          const context = { ...selection.context, refine: true };
          if (film) context.selected_uid = selection.hits[1].item.uid;
          assert.deepEqual(request.context, context);
          const data = await response.json();
          assert.equal(data.selection_unchanged, true);
          await chat.getByText(data.message, { exact: true }).last().waitFor();
          assert.equal(await input.evaluate(el => el === document.activeElement), true);
        }
        if (film && reduced) await page.locator('.film-assistant-dock .ivi-link').focus();
        await page.keyboard.press('Escape');
        await page.waitForFunction(selector => document.activeElement?.matches(selector), film ? '.film-assistant' : '.discuss');
        if (film) {
          assert.equal(await page.locator('.details-sheet').isVisible(), true);
          await page.keyboard.press('Escape');
          await page.waitForFunction(() => document.activeElement === document.querySelectorAll('.movie-result')[1]);
        }
      }
    }
    assert.deepEqual(errors, []);
    console.log(`${width}×${height}: оба круга сохраняют координаты, поле раскрывается влево, reduced motion, клавиатура и живые ответы прошли`);
  } finally { await page.close(); }
}

try {
  await check(1440, 900);
  await check(390, 844);
} finally { await browser.close(); }
