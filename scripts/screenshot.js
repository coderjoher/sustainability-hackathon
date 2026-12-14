// Screenshot a page of the running app in light or dark mode.
// Usage: node scripts/screenshot.js <view> <light|dark> <out.png> [port] [width] [height]
const { chromium } = require('playwright');
(async () => {
  const [view = 'Forecast', mode = 'light', out = 'shot.png', port = '8501', w = '1360', h = '900'] = process.argv.slice(2);
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: +w, height: +h }, deviceScaleFactor: 1 });
  await ctx.addInitScript((m) => {
    localStorage.setItem(`stActiveTheme-${location.pathname}-v2`, JSON.stringify(m === 'dark' ? 'Dark' : 'Light'));
  }, mode);
  const page = await ctx.newPage();
  page.on('pageerror', e => console.log('PAGE ERROR:', e.message));
  await page.goto(`http://localhost:${port}/?nav=${encodeURIComponent(view)}`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(2500);
  const errors = await page.locator('[data-testid="stException"], .stException').allInnerTexts();
  if (errors.length) console.log('STREAMLIT EXCEPTION:\n' + errors.join('\n---\n'));
  await page.screenshot({ path: out, fullPage: true });
  console.log('saved', out);
  await browser.close();
})();
