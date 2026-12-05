// Run against an isolated server with a missing scene index.
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
(async () => {
 const browser = await chromium.launch({executablePath:'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true});
 try {
  const page=await browser.newPage({viewport:{width:390,height:844}});
  await page.goto(process.env.UI_URL || 'http://127.0.0.1:8765');
  await page.locator('#landingQuery').fill('Ищу фильм с репликой “Без насилия”');
  await page.locator('#landingQuery').press('Enter');
  await page.getByRole('heading',{name:'Не удалось проверить совпадения в субтитрах'}).waitFor();
  await page.getByText('Поиск по субтитрам сейчас недоступен. Совпадения в репликах и сценах не проверены.').waitFor();
  await page.getByRole('button',{name:'Сеанс — новый поиск'}).click();
  await page.locator('#landingQuery').fill('Помню фильм, где аристократ нанимает помощника');
  await page.locator('#landingQuery').press('Enter');
  await page.getByRole('button',{name:'Подробнее: 1+1'}).waitFor();
  await page.getByText('Поиск по субтитрам сейчас недоступен. Совпадения в репликах и сценах не проверены.').waitFor();
  console.log('Live degraded UI: unavailable quote and catalog fallback with warning passed at 390×844');
 } finally {await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
