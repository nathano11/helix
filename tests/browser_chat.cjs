// Driven by test_browser_chat.py. The model is a fixture, the UI and HTTP handlers are real.
const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const readline = require('node:readline');
const {chromium} = require(process.argv[3]);

async function main() {
  const browser = await chromium.launch({channel: process.env.HELIX_BROWSER_CHANNEL});
  const backend = spawn(process.argv[2], ['-u', '-c',
    "import runpy; runpy.run_path('tests/test_browser_chat.py')['serve_browser']()"],
    {stdio: ['pipe', 'pipe', 'inherit']});
  const pending = new Map();
  const lines = readline.createInterface({input: backend.stdout});
  lines.on('line', line => {
    const {id, ...reply} = JSON.parse(line);
    pending.get(id).resolve(reply);
    pending.delete(id);
  });
  backend.on('exit', code => {
    for (const {reject} of pending.values()) reject(new Error('Test handler exited: ' + code));
  });
  let nextId = 0;
  try {
    const page = await browser.newPage({viewport: {width: 390, height: 844}});
    page.setDefaultTimeout(8000);
    const calls = [], failures = [];
    page.on('pageerror', err => failures.push(err.message));
    page.on('console', msg => {
      if (/content security policy|refused to (frame|display)/i.test(msg.text())) failures.push(msg.text());
    });
    await page.route('**/*', async route => {
      const req = route.request(), url = new URL(req.url());
      assert.equal(url.origin, 'http://127.0.0.1:8092');
      const path = url.pathname + url.search, body = req.postData();
      calls.push({path, body});
      const id = ++nextId;
      const response = new Promise((resolve, reject) => pending.set(id, {resolve, reject}));
      backend.stdin.write(JSON.stringify({id, path, method: req.method(), headers: await req.allHeaders(), body}) + '\n');
      await route.fulfill(await response);
    });
    await page.goto('http://127.0.0.1:8092/');
    const menu = page.locator('#menuBtn'), modal = page.locator('#modal'), frame = page.frameLocator('#frame');
    const open = async name => {
      await menu.click();
      await page.locator('#menu').getByRole('button', {name, exact: true}).click();
      await modal.waitFor({state: 'visible'});
    };
    await frame.getByLabel('Username').fill('reader');
    await frame.getByLabel('Password').fill('browser-fixture-only');
    await frame.getByRole('button', {name: 'Sign in'}).click();
    await modal.waitFor({state: 'hidden'});
    assert.equal(await page.evaluate(() => contextFor('x'.repeat(600001)).at(-1).content.length), 600001);
    assert.equal(await page.evaluate(() => chatConfig.max_messages), 64);
    assert.deepEqual(await page.locator('button:visible').allTextContents(),
                     ['Menu', 'Attach', '/ Commands', 'Send']);
    assert(calls.every(call => ['/', '/api/user/me', '/api/user/login', '/favicon.ico'].includes(call.path)));
    await open('Settings');
    const temperature = frame.getByLabel('Temperature');
    await temperature.fill('0.37');
    await frame.getByRole('button', {name: 'Save chat settings'}).click();
    await temperature.focus();
    await page.keyboard.press('Escape');
    await modal.waitFor({state: 'hidden'});
    assert(await menu.evaluate(node => node === document.activeElement), 'Closing restores menu focus');
    await open('Settings');
    assert.equal(await frame.getByLabel('Temperature').inputValue(), '0.37');
    await page.locator('#mclose').click();
    await open('Research');
    await frame.locator('#researchTopic').waitFor();
    await frame.locator('#researchState').filter({hasText: 'completed cycles'}).waitFor();
    assert(await frame.locator('#researchStart').isEnabled());
    await page.locator('#mclose').click();
    await open('Benchmarks');
    assert.equal(await frame.locator('#benchBase').inputValue(), 'http://127.0.0.1:8092/v1');
    await page.locator('#mclose').click();
    for (const name of ['Status', 'Learning', 'Memory', 'Tools', 'Company']) {
      await open(name);
      await frame.locator('details[open] pre').first().filter({hasText: /^\s*(?:\{|\[)/}).waitFor();
      await page.locator('#mclose').click();
    }
    await open('Extensions');
    await frame.locator('#extensionsSummary').filter({hasText: 'tools'}).waitFor();
    await page.locator('#mclose').click();
    await open('Geometry lab');
    await frame.getByRole('heading', {name: 'Residue views'}).waitFor();
    await frame.getByRole('link', {name: /Back to workspace/}).click();
    await modal.waitFor({state: 'hidden'});
    const composer = page.locator('#input');
    const pixel = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+j3XkAAAAASUVORK5CYII=', 'base64');
    await page.locator('#files').setInputFiles([
      {name: 'sample.txt', mimeType: 'text/plain', buffer: Buffer.from('Browser attachment content')},
      {name: 'pixel.png', mimeType: 'image/png', buffer: pixel}
    ]);
    await composer.fill('Read this file.');
    await composer.press('Enter');
    await page.getByText('Browser smoke reply', {exact: true}).waitFor();
    const sent = JSON.parse(calls.find(call => call.path === '/api/chat-stream').body);
    assert.equal(sent.temperature, 0.37);
    assert.match(sent.messages.at(-1).content, /Browser attachment content/);
    assert.equal(await composer.inputValue(), '');
    await composer.fill('Continue');
    await composer.press('Enter');
    await page.getByText('Conversation retained.', {exact: true}).waitFor();
    await page.locator('#commandBtn').click();
    await page.locator('#commands').getByRole('button', {name: '/help', exact: true}).click();
    assert.equal((await composer.inputValue()).trim(), '/help');
    await composer.press('Enter');
    await page.locator('.turn.assistant .content').last().filter({hasText: '/clear'}).waitFor();
    await Promise.all([page.waitForResponse(res => res.url().endsWith('/api/user/me')), page.reload()]);
    await open('Chats');
    await frame.locator('.chat-row button').first().click();
    await modal.waitFor({state: 'hidden'});
    await page.getByText('Conversation retained.', {exact: true}).waitFor();
    assert.equal(await page.locator('.turn').count(), 6, 'restored turns should not be duplicated');
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'mobile shell fits');
    assert.deepEqual(failures, []);
  } finally {
    backend.stdin.end();
    await browser.close();
    lines.close();
  }
}

main().catch(err => { console.error(err); process.exitCode = 1; });
