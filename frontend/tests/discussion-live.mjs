// Run with UI_URL pointing to the current frontend and a real, loaded catalog API.
import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true });
const out = process.env.UI_SCREENSHOTS;
if (out) await mkdir(out, { recursive: true });

async function check(width, height) {
  const page = await browser.newPage({ viewport: { width, height }, reducedMotion: 'reduce' });
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));
  const shot = async name => {
    if (out) {
      await page.evaluate(async () => {
        await document.fonts.ready;
        await Promise.race([
          Promise.allSettled([...document.querySelectorAll('main img')].map(img => img.decode())),
          new Promise(resolve => setTimeout(resolve, 6000)),
        ]);
      });
      await page.screenshot({path: join(out, width + '-' + name + '.png'),timeout:15000});
    }
  };
  async function send(input, query) {
    await input.fill(query);
    const reply = page.waitForResponse(r => r.url().endsWith('/api/search') && r.request().postDataJSON().query === query);
    await input.press('Enter');
    const network = await reply;
    assert.equal(network.status(), 200);
    return { payload: network.request().postDataJSON(), data: await network.json() };
  }
  async function checkCards(data) {
    const cards = page.locator('.movie-result');
    await cards.first().waitFor();
    assert.deepEqual(await cards.locator('h2').allTextContents(), data.hits.map(h => h.item.title));
  }
  await page.goto(process.env.UI_URL || 'http://127.0.0.1:8765');
  await shot('home');
  const catalog = page.getByRole('textbox', { name: 'Поиск по всему каталогу' });
  const first = await send(catalog, 'Французские комедии');
  await checkCards(first.data);
  const pager = page.getByRole('button', {name:'Показать ещё'});
  const more = page.waitForResponse(r => r.url().endsWith('/api/search') && r.request().postDataJSON().cursor);
  await pager.focus();
  await pager.press('Enter');
  const page2 = await (await more).json();
  await page.locator('.movie-result').nth(first.data.hits.length).waitFor();
  assert.equal(await page.locator('.movie-result').count(), first.data.hits.length + page2.hits.length);
  assert.equal(await page.locator('.movie-result').nth(first.data.hits.length).evaluate(el=>el === document.activeElement), true);
  await page.evaluate(() => window.scrollTo(0,0));
  const trigger = page.getByRole('button', { name: 'Обсудить подборку' });
  await trigger.click();
  const chat = page.locator('#discussion');
  const input = chat.getByRole('textbox', { name: 'Уточнить эту подборку' });
  assert.equal(await input.evaluate(el=>el===document.activeElement), true);
  assert.equal(await chat.evaluate(el=>el.matches('dialog:modal')), width < 761);
  const refinement = await send(input, 'Только до 2000 года');
  assert.equal(refinement.payload.conversation_id, first.payload.conversation_id);
  assert.deepEqual(refinement.payload.context, {...first.data.context, refine: true});
  await chat.getByText(refinement.data.message, { exact:true }).last().waitFor();
  await checkCards(refinement.data);
  await shot('discussion');
  await input.press('Escape');
  await trigger.waitFor();
  await page.waitForFunction(()=>document.activeElement?.className==='discuss');
  await shot('results');
  await trigger.click();
  if (width < 761) await page.getByRole('button', { name: 'Закрыть чат' }).click();
  const fresh = await send(catalog, 'Французский боевик про угнанный истребитель');
  assert.notEqual(fresh.payload.conversation_id, first.payload.conversation_id);
  assert.equal(fresh.payload.context, undefined);
  await checkCards(fresh.data);
  assert.equal(await chat.count(),0);
  await page.getByRole('button', {name:'Подробнее: Рыцари неба'}).click();
  await page.getByRole('dialog',{name:'Почему подходит'}).waitFor();
  assert.equal(await page.locator('.src').count(),fresh.data.hits[0].reasons.length);
  assert.equal(await page.getByRole('link',{name:'Открыть на Иви'}).count(),1);
  await page.keyboard.press('Escape');
  await trigger.click();
  await chat.getByText(first.payload.query,{exact:true}).waitFor({state:'detached'});
  await page.getByRole('button', { name: 'Закрыть чат' }).click();
  const ambiguous = await send(catalog, 'Фильмы с участием Philippe Girard');
  assert.equal(ambiguous.data.status, 'needs_clarification');
  await page.getByRole('heading', { name: ambiguous.data.clarification.question }).waitFor();
  await trigger.click();
  const choice = ambiguous.data.clarification.options.find(option => option.includes('Филипп Жирар'));
  const answered = page.waitForResponse(r => r.url().endsWith('/api/search') && r.request().postDataJSON().query === choice);
  await chat.getByRole('button', { name: choice, exact:true }).click();
  const selected = await answered;
  assert.deepEqual(selected.request().postDataJSON().context, {...ambiguous.data.context, refine: true});
  await checkCards(await selected.json());
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth), true);
  assert.deepEqual(errors,[]);
  console.log(width+'×'+height, 'live catalog, pagination, chat refine, focus, separate global search, reason panel, real clarification and option passed');
  await page.close();
}
try {
  await check(1440,900);
  await check(390,844);
} finally { await browser.close(); }
