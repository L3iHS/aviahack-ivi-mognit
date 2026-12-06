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
    const direction = id === 'film-discussion' ? -1 : 1;
    assert.ok(frames.some(frame => direction * (frame.left - final.left) > 20), 'Поле выдвигается от кнопки');
    assert.ok(frames.some(frame => frame.face > 0 && frame.arrow < 1), 'Робот виден в начале превращения');
  }
  const chat = page.locator('#' + id);
  const input = chat.getByRole('textbox');
  assert.equal(await input.evaluate(el => el === document.activeElement), true);
  assert.equal(await trigger.isVisible(), false);
  const panel = chat.locator('.thread-panel');
  if (await panel.count()) {
    const pane = await panel.boundingBox();
    const form = await chat.locator('.talk-form').boundingBox();
    assert.ok(pane.y + pane.height <= form.y);
  } else assert.equal(id, 'film-discussion');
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
    const withStory = selection.hits.findIndex(hit => hit.arc);
    const withoutStory = selection.hits.findIndex(hit => !hit.arc);
    assert.ok(withStory >= 0 && withoutStory >= 0);
    const cards = page.locator('.movie-result');
    await cards.nth(Math.max(withStory, withoutStory)).waitFor();
    const sheet = page.locator('.details-sheet');
    const ivi = sheet.getByRole('link', { name: 'Открыть на Иви' });
    const theme = page.getByRole('button', { name: 'Светлая тема чата' });
    const bodyColor = await page.locator('body').evaluate(el => getComputedStyle(el).backgroundColor);
    assert.equal(await theme.getAttribute('aria-pressed'), 'false');
    assert.deepEqual(await page.locator('.result-shortcuts button').evaluateAll(buttons => buttons.map(button => button.getAttribute('aria-label'))),
      ['Светлая тема чата', 'История поисков', 'Сеанс — на главную']);
    await theme.click();
    assert.equal(await theme.getAttribute('aria-pressed'), 'true');
    for (const reduced of [false, true]) {
      await page.emulateMedia({ reducedMotion: reduced ? 'reduce' : 'no-preference' });
      for (const index of [null, withStory, withoutStory]) {
        const film = index !== null;
        const card = film && cards.nth(index);
        if (film) {
          await card.press('Enter');
          await sheet.evaluate(el => Promise.all(el.getAnimations().map(anim => anim.finished)));
          const watch = await ivi.boundingBox();
          const action = await sheet.locator('.detail-media .film-assistant').boundingBox();
          assert.ok(action.x >= watch.x + watch.width && Math.abs(action.y - watch.y) < 1);
        }
        const trigger = page.locator(film ? '.film-assistant' : '.discuss');
        const { chat, input } = await openComposer(page, trigger, film ? 'film-discussion' : 'discussion', reduced, phone);
        assert.equal(await chat.getAttribute('data-theme'), 'light');
        assert.equal(await chat.evaluate(el => getComputedStyle(el).colorScheme), 'light');
        assert.equal(await page.locator('body').evaluate(el => getComputedStyle(el).backgroundColor), bodyColor);
        assert.equal(await chat.evaluate(el => el.matches('dialog:modal')), phone && !film);
        if (!film && width >= 1440) {
          const bounds = await chat.boundingBox();
          assert.ok(bounds.width >= (width === 1920 ? 590 : 495), 'Collection chat expands on wide screens');
          assert.ok(bounds.x >= 0 && bounds.x + bounds.width <= width);
        }
        if (film) {
          const link = await ivi.boundingBox();
          const form = await chat.locator('.talk-form').boundingBox();
          assert.ok(link.x + link.width <= form.x || form.x + form.width <= link.x
            || link.y + link.height <= form.y || form.y + form.height <= link.y, 'Ссылка Иви доступна при открытии поля');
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
          if (film) context.selected_uid = selection.hits[index].item.uid;
          assert.deepEqual(request.context, context);
          const data = await response.json();
          assert.equal(data.selection_unchanged, true);
          await chat.getByText(data.message, { exact: true }).last().waitFor();
          if (film) {
            const pane = await chat.locator('.thread-panel').boundingBox();
            const form = await chat.locator('.talk-form').boundingBox();
            assert.ok(pane.y + pane.height <= form.y);
          }
          assert.equal(await input.evaluate(el => el === document.activeElement), true);
        }
        if (film && reduced) await ivi.focus();
        await page.keyboard.press('Escape');
        await page.waitForFunction(selector => document.activeElement?.matches(selector), film ? '.film-assistant' : '.discuss');
        if (film) {
          assert.equal(await sheet.isVisible(), true);
          await page.keyboard.press('Escape');
          await page.waitForFunction(i => document.activeElement === document.querySelectorAll('.movie-result')[i], index);
        }
      }
    }
    await page.reload();
    await page.getByRole('button', { name: 'История поисков' }).click();
    await page.locator('.history-query').first().click();
    assert.equal(await theme.getAttribute('aria-pressed'), 'true');
    await theme.click();
    assert.equal(await theme.getAttribute('aria-pressed'), 'false');
    await page.locator('.discuss').click();
    assert.equal(await page.locator('#discussion').getAttribute('data-theme'), 'dark');
    assert.deepEqual(errors, []);
    console.log(`${width}×${height}: обе темы, сохранение выбора, кнопка «Иви», анимация и живой ответ`);
  } finally { await page.close(); }
}

try {
  await check(1920, 1080);
  await check(1440, 900);
  await check(390, 844);
} finally { await browser.close(); }
