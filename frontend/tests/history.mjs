// Run against the built UI: PLAYWRIGHT_PATH=/path/to/playwright node frontend/tests/history.mjs
import { createRequire } from 'node:module';
import assert from 'node:assert/strict';
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true });
try {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  const requests = [];
  const snapshotId = 'a'.repeat(64);
  await page.route('**/api/health', route => route.fulfill({ json: {
    service: 'ivi-foundation', ui: 'seans', build: 'test', snapshot_id: snapshotId, modes: {},
  } }));
  await page.route('**/api/search', async route => {
    const request = route.request().postDataJSON();
    requests.push(request);
    if (request.cursor) {
      await route.fulfill({ status: 409, json: { status: 'error', code: 'snapshot_mismatch' } });
      return;
    }
    await route.fulfill({ json: { hits: [], status: 'no_results', context: { turns: [request.query] }, next_cursor: request.query === 'Проверка страницы' ? 'cursor' : null, snapshot_id: snapshotId } });
  });
  await page.goto(process.env.UI_URL || 'http://127.0.0.1:8765');
  // Old v1 snapshots have no build field and remain restorable.
  await page.evaluate(() => localStorage.setItem('seans.search.v1', JSON.stringify([{ id: 'legacy', conversation: 'old', query: 'Старая подборка', response: { hits: [], status: 'no_results', context: { turns: ['old'] } } }])));
  await page.reload();
  await page.getByRole('button', { name: 'История поисков' }).click();
  await page.getByRole('button', { name: 'Старая подборка', exact: true }).click();
  await page.getByText('Сборка сохранённого ответа неизвестна').waitFor();
  await page.locator('#mobileQuery').fill('Первый поиск');
  await page.locator('.mobbar').getByRole('button', { name: 'Найти' }).click();
  await page.getByRole('button', { name: 'Первый поиск', exact: true }).waitFor();
  await page.locator('#mobileQuery').fill('Уточнение');
  await page.locator('.mobbar').getByRole('button', { name: 'Найти' }).click();
  await page.getByRole('button', { name: 'Уточнение', exact: true }).waitFor();
  assert.equal(requests[1].context.refine, true);
  assert.deepEqual(requests[1].context.turns, ['Первый поиск']);
  await page.getByRole('button', { name: 'История поисков' }).click();
  await page.getByRole('button', { name: 'Удалить из истории: Первый поиск' }).click();
  await page.getByRole('button', { name: 'Закрыть' }).waitFor();
  await page.reload();
  await page.getByRole('button', { name: 'История поисков' }).click();
  assert.equal(await page.getByRole('button', { name: 'Первый поиск', exact: true }).count(), 0);
  await page.getByRole('button', { name: 'Повторить поиск: Уточнение' }).click();
  await page.getByRole('button', { name: 'Уточнение', exact: true }).first().waitFor();
  assert.deepEqual(requests.at(-1).context.turns, ['Первый поиск']);
  assert.equal(requests.at(-1).context.refine, true);
  await page.getByText('Снимок сохранённого ответа: aaaaaaaaaaaa').waitFor();
  await page.getByRole('button', { name: 'История поисков' }).click();
  await page.keyboard.press('Escape');
  assert.equal(await page.getByRole('button', { name: 'История поисков' }).evaluate(el => el === document.activeElement), true);
  await page.locator('#mobileQuery').fill('Проверка страницы');
  await page.locator('.mobbar').getByRole('button', { name: 'Найти' }).click();
  await page.getByRole('button', { name: 'Показать ещё' }).click();
  await page.getByText('Страница подборки устарела').waitFor();
  assert.equal(requests.at(-1).snapshot_id, snapshotId);
  console.log('History UI: legacy restore, refinement, delete, reload, repeat, build label and keyboard close passed');
} finally { await browser.close(); }
