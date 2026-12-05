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
  async function assertNoDiagnostics() {
    const body = await page.locator('body').innerText();
    assert.doesNotMatch(body, /Текущий сервер|Снимок сохранённого ответа|Сборка сохранённого ответа|Версия данных не определена|aaaaaaaaaaaa|FTS|E5 сцен|E5 сюжетов/);
    assert.equal(await page.locator(`[title="${snapshotId}"]`).count(), 0);
  }
  await page.route('**/api/health', route => route.fulfill({ json: {
    service: 'ivi-foundation', ui: 'seans', build: 'test', snapshot_id: snapshotId, modes: {},
  } }));
  await page.route('**/api/search', async route => {
    const request = route.request().postDataJSON();
    requests.push(request);
    if (request.query === 'Проверка повтора' && requests.filter(r => r.query === request.query).length === 1) {
      await route.fulfill({ status: 500, json: { status: 'error' } });
      return;
    }
    if (request.cursor) {
      await route.fulfill({ status: 409, json: { status: 'error', code: 'snapshot_mismatch' } });
      return;
    }
    await route.fulfill({ json: { hits: [], status: 'no_results', context: { turns: [...(request.context?.turns || []), request.query] }, next_cursor: request.query === 'Проверка страницы' ? 'cursor' : null, snapshot_id: snapshotId } });
  });
  await page.goto(process.env.UI_URL || 'http://127.0.0.1:8765');
  await assertNoDiagnostics();
  // Old v1 snapshots have no build field and remain restorable.
  await page.evaluate(() => localStorage.setItem('seans.search.v1', JSON.stringify([{ id: 'legacy', conversation: 'old', query: 'Старая подборка', response: { hits: [], status: 'no_results', context: { turns: ['old'] } } }])));
  await page.reload();
  await page.getByRole('button', { name: 'История поисков' }).click();
  await assertNoDiagnostics();
  await page.getByRole('button', { name: 'Старая подборка', exact: true }).click();
  await page.getByRole('heading', { name: 'Старая подборка', exact: true }).waitFor();
  assert.equal(requests.length, 0);
  await assertNoDiagnostics();
  const catalog = page.getByRole('textbox', { name: 'Поиск по всему каталогу' });
  await catalog.fill('Первый поиск');
  await catalog.press('Enter');
  await page.getByRole('heading', { name: 'Первый поиск', exact: true }).waitFor();
  assert.equal(requests[0].context, undefined);
  assert.notEqual(requests[0].conversation_id, 'old');
  const discuss = page.getByRole('button', { name: 'Обсудить подборку' });
  await discuss.click();
  const reply = page.getByRole('textbox', { name: 'Уточнить эту подборку' });
  await reply.fill('Уточнение');
  await reply.press('Enter');
  await page.locator('.talk-log .talk-user').filter({ hasText: 'Уточнение' }).waitFor();
  await page.waitForFunction(() => JSON.parse(localStorage.getItem('seans.search.v1'))[0].query === 'Уточнение');
  await page.keyboard.press('Escape');
  await page.waitForFunction(() => document.activeElement?.className === 'discuss');
  assert.equal(requests[0].conversation_id, requests[1].conversation_id);
  assert.equal(requests[1].context.refine, true);
  assert.deepEqual(requests[1].context.turns, ['Первый поиск']);
  await page.getByRole('button', { name: 'История поисков' }).click();
  await page.getByRole('button', { name: 'Удалить из истории: Первый поиск' }).click();
  await page.getByRole('button', { name: 'Закрыть' }).waitFor();
  await page.reload();
  await page.getByRole('button', { name: 'История поисков' }).click();
  assert.equal(await page.getByRole('button', { name: 'Первый поиск', exact: true }).count(), 0);
  await page.getByRole('button', { name: 'Повторить поиск: Уточнение' }).click();
  await page.getByText('Уточнение · Уточнение', {exact:true}).waitFor();
  assert.deepEqual(requests.at(-1).context.turns, ['Первый поиск']);
  assert.equal(requests.at(-1).context.refine, true);
  await assertNoDiagnostics();
  await page.getByRole('button', { name: 'История поисков' }).click();
  await page.keyboard.press('Escape');
  assert.equal(await page.getByRole('button', { name: 'История поисков' }).evaluate(el => el === document.activeElement), true);
  await catalog.fill('Проверка страницы');
  await catalog.press('Enter');
  await page.getByRole('heading', { name: 'Проверка страницы' }).waitFor();
  assert.equal(requests.at(-1).context, undefined);
  assert.notEqual(requests.at(-1).conversation_id, requests[1].conversation_id);
  await page.getByRole('button', { name: 'Показать ещё' }).click();
  await page.getByText('Страница подборки устарела').waitFor();
  assert.equal(requests.at(-1).snapshot_id, snapshotId);
  await page.getByRole('button', { name: 'Рассчитать подборку заново' }).click();
  await page.getByRole('button', { name: 'Показать ещё' }).waitFor();
  assert.equal(requests.at(-1).cursor, undefined);
  await assertNoDiagnostics();
  await discuss.click();
  await reply.fill('Проверка повтора');
  await reply.press('Enter');
  await page.getByRole('alert').getByRole('button', {name:'Повторить'}).click();
  await page.waitForFunction(() => JSON.parse(localStorage.getItem('seans.search.v1'))[0].query === 'Проверка повтора');
  assert.deepEqual(requests.at(-2),requests.at(-1));
  assert.equal(await page.locator('.talk-log .talk-user').filter({hasText:'Проверка повтора'}).count(),1);
  console.log('History UI: legacy restore, refinement, delete, reload, repeat, hidden diagnostics, stale page recovery and keyboard close passed');
} finally { await browser.close(); }
