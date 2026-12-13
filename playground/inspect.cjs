// Optional browser smoke test and timings. No test server or network needed.
// Supply Playwright through NODE_PATH. Use the same release Wasm as bench.mjs.
const assert = require("node:assert/strict");
const path = require("node:path");
const { gzipSync } = require("node:zlib");
const { readFileSync } = require("node:fs");
const { chromium } = require("playwright");

async function inspect(browser) {
  const wasm = readFileSync(path.join(__dirname, "target/wasm32-unknown-unknown/release/architectura_playground.wasm"));
  const body = gzipSync(wasm);
  const page = await browser.newPage({ viewport: { width: 1440, height: 920 } });
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  const origin = "http://localhost:3003";
  await page.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.origin !== origin) return route.abort();
    const name = path.basename(url.pathname) || "index.html";
    if (name.endsWith(".gz")) return route.fulfill({ body });
    return route.fulfill({ path: path.join(__dirname, "web", name) });
  });
  await page.goto(origin);
  await page.waitForSelector(".disasm-row");
  const preset = async prefix => {
    const option = page.locator("#preset-select option").filter({ hasText: prefix });
    await page.selectOption("#preset-select", await option.getAttribute("value"));
  };
  const detail = () => page.locator(".byte-detail").innerText();
  const click = selector => page.locator(selector).first().click();

  await preset("Code as data");
  assert.match(await detail(), /RCX write removed/);
  assert.equal(await page.locator(".byte-context mark").innerText(), "33");
  await click('[data-stage-idx="0"]');
  assert.doesNotMatch(await detail(), /write removed|Forwarded/);
  await click('[data-stage-idx="3"]');
  await click("#map-code");
  assert.match(await detail(), /Implicit zero/);
  await page.reload();
  await page.waitForSelector(".byte-detail");
  assert.equal(await page.isChecked("#map-code"), false);
  await click("#map-code");
  await click('[data-dock-sp="1"]');
  assert.match(await detail(), /Initial memory/);
  assert.doesNotMatch(await detail(), /Forwarded/);
  await preset("Stack bytes");
  assert.match(await detail(), /0x1122aa44/);
  for (const width of [1440, 1081, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 920 });
    await click('[data-offset="1"]');
    await click('.byte-context [data-byte-step="2"]');
    assert.match(await detail(), /33 → aa/);
    await click('.byte-context [data-byte-step="3"]');
    assert.equal(await page.locator(".byte-context mark").innerText(), "aa");
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth &&
      [...document.querySelectorAll(".byte-table,.byte-detail")].every(e => e.scrollWidth <= e.clientWidth + 1)));
  }

  await page.setViewportSize({ width: 1440, height: 920 });
  const rows = await page.evaluate(() => {
    const rows = [];
    for (let round = -5; round < 50; ++round) {
      for (const [action, selector] of [
        ["select", '[data-offset="1"]'],
        ["writer", '.byte-context [data-byte-step="2"]'],
        ["reader", '.byte-context [data-byte-step="3"]'],
        ["reset", '[data-offset="0"]'],
      ]) {
        const button = document.querySelector(selector);
        const start = performance.now();
        button.click();
        void document.querySelector(".byte-detail").offsetHeight;
        if (round >= 0) rows.push([round, action, (performance.now() - start).toFixed(2)]);
      }
    }
    return rows;
  });
  await page.fill("#hex-input", "31 c");
  await click("#analyze-btn");
  assert.ok(await page.isVisible("#error-banner"));
  assert.equal(await page.locator(".byte-table").count(), 0);
  // An unsupported address calculation must not fabricate a memory event.
  await page.selectOption("#arch-select", "aarch64");
  await page.fill("#hex-input", "20 00 00 18 01 00 80 52 21 00 80 52");
  await page.check("#map-code");
  await click("#analyze-btn");
  await click('[data-tab="bytes"]');
  assert.match(await detail(), /Incomplete execution.*aarch64\.memory\.address/);
  assert.equal(await page.locator(".byte-event").count(), 0);
  assert.deepEqual(errors, []);
  console.error("Chromium", browser.version(), "passed inspector checks");
  console.log("round,action,ms");
  for (const row of rows) console.log(row.join(","));
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM || undefined });
  try {
    await inspect(browser);
  } finally {
    await browser.close();
  }
})().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
