// Exercise the real search response with controlled image proportions and failures.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium, webkit } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const origin = process.env.UI_URL || 'http://127.0.0.1:8765';
const poster = new URL('/banner-test-poster.svg', origin).href;
const widePoster = new URL('/banner-test-wide.svg', origin).href;
const brokenPoster = new URL('/banner-test-missing.svg', origin).href;
const stillSource = 'https://www.ivi.ru/watch/573916';
const still = '/api/stills/banner_test_01.jpg';
const brokenStill = '/api/stills/banner_test_02.jpg';

const browser = process.env.UI_BROWSER === 'webkit' ? await webkit.launch() : await chromium.launch({
  executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
});

try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  let releasePoster;
  const posterReady = new Promise(resolve => { releasePoster = resolve; });

  function sendImage(route, width, height) {
    return route.fulfill({
      contentType: 'image/svg+xml',
      body: `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><rect width="100%" height="100%" fill="#725044"/></svg>`,
    });
  }

  await page.route(poster, async route => {
    await posterReady;
    await sendImage(route, 640, 982);
  });
  await page.route(widePoster, route => sendImage(route, 1600, 640));
  await page.route(brokenPoster, route => route.fulfill({ status: 404 }));
  let stillRequests = 0;
  await page.route('**' + still, route => {
    stillRequests += 1;
    return sendImage(route, 1600, 640);
  });
  await page.route('**' + brokenStill, route => route.fulfill({ status: 404 }));

  let images = { poster };
  let searches = 0;
  await page.route('**/api/search', async route => {
    const response = await route.fetch();
    const data = await response.json();
    assert.ok(data.hits.length > 0);
    const top = data.hits[0];
    top.item.uid = 'm:999999999';
    top.item.poster = images.poster;
    if (images.still) {
      top.reasons.unshift({ kind: 'still', text: 'Контрольный кадр', image_url: images.still, source_page: stillSource });
    }
    searches += 1;
    await route.fulfill({ response, json: data });
  });
  await page.goto(origin);

  const banner = page.locator('.lead-banner');
  const lead = banner.locator('.lead-result');
  const art = banner.locator('.lead-art img');
  async function search(query) {
    const field = page.getByRole('textbox', { name: 'Поиск по всему каталогу' });
    await field.fill(query);
    const pending = page.waitForResponse(response => response.url().endsWith('/api/search') && response.request().postDataJSON().query === query);
    await field.press('Enter');
    const response = await pending;
    const [hit] = (await response.json()).hits;
    await lead.getByRole('heading', { name: hit.item.title }).waitFor();
    return hit;
  }

  async function loaded(url) {
    await page.waitForFunction(src => {
      const img = document.querySelector('.lead-art img');
      return img?.complete && img.naturalWidth > 0 && img.src === src;
    }, new URL(url, origin).href);
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  }

  function framing() {
    return art.evaluate(img => {
      const layer = img.closest('.lead-art').getBoundingClientRect();
      const bounds = img.getBoundingClientRect();
      const fit = getComputedStyle(img).objectFit;
      const scaleX = bounds.width / img.naturalWidth;
      const scaleY = bounds.height / img.naturalHeight;
      const uniform = fit === 'cover' ? Math.max(scaleX, scaleY) : Math.min(scaleX, scaleY);
      const visibleWidth = Math.min(layer.right, bounds.right) - Math.max(layer.left, bounds.left);
      const visibleHeight = Math.min(layer.bottom, bounds.bottom) - Math.max(layer.top, bounds.top);
      return {
        width: bounds.width,
        layerWidth: layer.width,
        right: bounds.right,
        layerRight: layer.right,
        visibleX: visibleWidth / Math.max(bounds.width, img.naturalWidth * uniform),
        visibleY: visibleHeight / Math.max(bounds.height, img.naturalHeight * uniform),
      };
    });
  }

  async function checkBackdrop() {
    const bounds = await banner.boundingBox();
    const capture = await page.screenshot({clip: bounds});
    const [left, third, right] = await page.evaluate(async data => {
      const screenshot = new Image();
      screenshot.src = 'data:image/png;base64,' + data;
      await screenshot.decode();
      const canvas = document.createElement('canvas');
      canvas.width = screenshot.naturalWidth;
      canvas.height = screenshot.naturalHeight;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(screenshot, 0, 0);
      return [.06, .34, .87].map(fraction => {
        const [red, , blue] = ctx.getImageData(Math.floor(canvas.width * fraction), Math.floor(canvas.height * .32), 1, 1).data;
        return red - blue;
      });
    }, capture.toString('base64'));
    assert.ok(third > 6, 'The poster color reaches the left third of the banner');
    assert.ok(left < third && third < right, 'Artwork darkens gradually toward the left edge');
  }

  await search('Брат');
  await page.evaluate(() => document.fonts.ready);
  const titleBefore = await lead.getByRole('heading').boundingBox();
  releasePoster();
  await loaded(poster);
  assert.deepEqual(await lead.getByRole('heading').boundingBox(), titleBefore, 'Image load preserves the banner layout');
  const portraitFrame = await framing();
  assert.ok(portraitFrame.visibleY > .48, 'A vertical poster retains about half its height in a wide banner');
  assert.ok(Math.abs(portraitFrame.right - portraitFrame.layerRight) < 1, 'The portrait reaches the right edge');
  await checkBackdrop();
  await page.setViewportSize({ width: 1920, height: 1080 });
  assert.ok((await framing()).visibleY > .44, 'The portrait keeps its framing on an extra-wide screen');
  await checkBackdrop();
  await page.setViewportSize({ width: 1440, height: 900 });

  await page.reload();
  await page.getByRole('button', { name: 'История поисков' }).click();
  await page.getByRole('button', { name: 'Брат', exact: true }).click();
  await loaded(poster);
  assert.equal(searches, 1, 'The saved selection restores the same framing without a search');

  const details = page.getByRole('dialog', { name: 'Почему подходит' });
  async function openDetails() {
    await lead.getByRole('button', { name: /^Подробнее:/ }).click();
    await details.waitFor();
  }
  async function closeDetails() {
    await page.keyboard.press('Escape');
    await details.waitFor({ state: 'detached' });
  }

  images = { poster, still };
  await search('Рыцари неба');
  await loaded(poster);
  assert.equal(await lead.locator('.lead-reason').innerText(), 'Кадр найден по описанию');
  let frame = await framing();
  assert.ok(frame.visibleY > .48, 'A screenshot match keeps the poster framing');
  assert.ok(Math.abs(frame.right - frame.layerRight) < 1, 'The matched film poster reaches the right edge');
  assert.equal(stillRequests, 0, 'The hero does not load the evidence image');
  await openDetails();
  const evidence = details.locator('.still-evidence');
  const screenshot = evidence.locator('.still-large');
  async function checkScreenshot() {
    assert.equal(await screenshot.getAttribute('src'), still);
    await screenshot.scrollIntoViewIfNeeded();
    await page.waitForFunction(() => {
      const img = document.querySelector('.details-sheet .still-large');
      return img?.complete && img.naturalWidth > 0;
    });
  }
  await checkScreenshot();
  assert.equal(await evidence.getByRole('link', { name: 'Контрольный кадр' }).getAttribute('href'), stillSource);
  assert.match(await evidence.locator('small').innerText(), /время в фильме не указано/);
  await closeDetails();

  images = { poster: widePoster, still };
  await search('Брат');
  await loaded(widePoster);
  frame = await framing();
  assert.ok(frame.width >= frame.layerWidth - 1, 'Compatible wide artwork fills the banner');
  const shade = await banner.locator('.lead-shade').evaluate(el => getComputedStyle(el).backgroundImage);
  assert.match(shade, /linear-gradient/);
  assert.match(shade, /radial-gradient/);

  await page.setViewportSize({ width: 390, height: 844 });
  frame = await framing();
  assert.ok(frame.visibleX > .55, 'Wide artwork keeps its subject visible on a phone');
  assert.equal(await banner.evaluate(el => el.getBoundingClientRect().width), 390);

  images = { poster, still: brokenStill };
  await search('Брат');
  await loaded(poster);
  assert.ok((await framing()).visibleY > .75);
  await openDetails();
  await evidence.waitFor();
  await screenshot.waitFor({ state: 'detached' });
  assert.equal(await evidence.getByRole('link', { name: 'Контрольный кадр' }).getAttribute('href'), stillSource);
  await closeDetails();

  images = { poster: brokenPoster, still };
  await search('Рыцари неба');
  await art.waitFor({ state: 'detached' });
  await openDetails();
  await checkScreenshot();
  await closeDetails();

  await page.unroute('**/api/search');
  await page.setViewportSize({ width: 1440, height: 900 });
  const blockedArt = url => /\/brat(?:-[^/]+)?\.jpg$/.test(url.pathname);
  await page.route(blockedArt, route => route.fulfill({ status: 404 }));
  const fallback = await search('Брат');
  await loaded(fallback.item.poster);
  await page.unroute(blockedArt);

  for (const [query, asset, format] of [
    ['Брат', 'brat', 'landscape'],
    ['1+1', 'intouchables', 'landscape'],
    ['Зелёная книга', 'green-book', 'landscape'],
    ['Рыцари неба', 'sky', 'landscape'],
    ['Брестская крепость', 'brest', 'portrait'],
  ]) {
    await search(query);
    const src = new URL(await art.getAttribute('src'), origin);
    assert.equal(src.origin, new URL(origin).origin);
    assert.match(src.pathname.split('/').at(-1), new RegExp('^' + asset + '(?:-[\\w-]+)?\\.jpg$'));
    await loaded(src.href);
    assert.equal(await banner.locator('.lead-art').getAttribute('data-format'), format);
    const layout = await framing();
    assert.ok(Math.abs(layout.right - layout.layerRight) < 1);
    if (format === 'landscape') assert.ok(layout.width >= layout.layerWidth - 1);
  }
  assert.deepEqual(errors, []);
  console.log('Banner framing: portrait framing and background fade, wide artwork, screenshot evidence, mobile crop, saved selection, prepared artwork and poster fallback passed.');
} finally { await browser.close(); }
