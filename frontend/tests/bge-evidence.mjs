// Run with UI_URL pointing to the React app served by a BGE-enabled API.
import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const out = process.env.UI_SCREENSHOTS;
if (out) await mkdir(out, { recursive: true });
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
});

async function details(page, query, title, uid) {
  const input = page.getByRole('textbox', { name: 'Поиск по всему каталогу' });
  await input.fill(query);
  const pending = page.waitForResponse(r => r.url().endsWith('/api/search') && r.request().postDataJSON().query === query);
  await input.press('Enter');
  const response = await pending;
  assert.equal(response.status(), 200);
  const data = await response.json();
  assert.equal(data.hits[0]?.item.uid, uid);
  await page.getByRole('button', { name: 'Подробнее: ' + title, exact: true }).click();
  const dialog = page.getByRole('dialog', { name: 'Почему подходит' });
  await dialog.waitFor();
  return dialog;
}

try {
  for (const viewport of [{ width: 390, height: 844 }, { width: 1440, height: 900 }]) {
    const page = await browser.newPage({ viewport, reducedMotion: 'reduce' });
    await page.goto(process.env.UI_URL || 'http://127.0.0.1:8765');
    const episode = await details(page, 'В какой серии Фандорин узнаёт о самоубийстве наследника Кокорина в Александровском саду?', 'Азазель', 'c:11077');
    const episodeSource = episode.locator('.src').filter({ hasText: 'Серия 2: Человек будущего' });
    assert.match(await episodeSource.innerText(), /Сезон 1/);
    assert.match(await episodeSource.innerText(), /Александровском саду/i);
    assert.match(await episodeSource.innerText(), /по смыслу/i);
    assert.doesNotMatch(await episodeSource.innerText(), /время в дорожке/);
    const link = episodeSource.getByRole('link', { name: /В Александровском саду/ });
    assert.match(await link.getAttribute('href'), /^https:\/\/www\.ivi\.ru\/watch\/(11077|azazel)\/?$/);
    assert.match(await episodeSource.locator('small').innerText(), /Иви · описание серии/);
    if (out) await page.screenshot({path: join(out, `episode-${viewport.width}.png`)});
    await episode.getByRole('button', { name: 'Закрыть' }).click();

    const scene = await details(page, 'Помню сцену, немцы сбрасывают на Брестскую крепость авиабомбу весом две тонны', 'Брестская крепость', 'm:39492');
    const track = scene.locator('.src').filter({ hasText: /двухтонную бомбу/i });
    assert.match(await track.innerText(), /двухтонную бомбу/i);
    assert.equal(await track.locator('small').count(), 0);
    assert.doesNotMatch(await scene.innerText(), /OpenSubtitles|время в дорожке|Brest_Fortress_2010_1CD/);
    assert.equal(await track.getByRole('link').count(), 0);
    if (out) await page.screenshot({path: join(out, `subtitle-${viewport.width}.png`)});
    await scene.getByRole('button', { name: 'Закрыть', exact: true }).click();

    const brat = await details(page, 'Помню фразу «Город — страшная сила»', 'Брат', 'm:33531');
    const quote = brat.locator('.src').filter({ hasText: /город\s*[-—]\s*страшная сила/i });
    await quote.waitFor();
    assert.equal(await quote.locator('small').count(), 0);
    assert.doesNotMatch(await brat.innerText(), /OpenSubtitles|время в дорожке|Brat_RUS_1997/);
    if (out) await page.screenshot({path: join(out, `brat-quote-${viewport.width}.png`)});
    await page.close();
    console.log(`Rendered verified episode and subtitle evidence at ${viewport.width}×${viewport.height}`);
  }
} finally {
  await browser.close();
}
