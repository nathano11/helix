// Driven by test_browser_chat.py. The model is a fixture, the UI and HTTP handlers are real.
// Opt in with HELIX_BROWSER_CHANNEL=chrome|msedge. A focused smoke test of the
// rebuilt page: sign in, the composer, Settings (Creativity auto-applies),
// a couple of panels, a streamed reply with an attachment, a command, and a
// reopened saved chat on a phone-sized viewport.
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
    const failures = [];
    page.on('pageerror', err => failures.push(err.message));
    page.on('console', msg => {
      if (/content security policy|refused to (frame|display)/i.test(msg.text())) failures.push(msg.text());
    });
    const calls = [];
    await page.route('**/*', async route => {
      const req = route.request(), url = new URL(req.url());
      assert.equal(url.origin, 'http://127.0.0.1:8092');
      // serve_browser() is a single-threaded stdio loop; keep long-lived SSE non-blocking.
      if (url.pathname === '/api/team/stream') {
        await route.fulfill({status: 200, contentType: 'text/event-stream', body: ': ok\n\n'});
        return;
      }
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

    // The sign-in dialog opens itself when signed out (it lives in the panel iframe).
    await modal.waitFor({state: 'visible'});
    await frame.locator('#username').fill('reader');       // #username, not the Create-account #regName
    await frame.locator('#password').fill('browser-fixture-only');
    await frame.locator('#loginForm').getByRole('button', {name: 'Sign in', exact: true}).click();
    await modal.waitFor({state: 'hidden'});

    // The server advertises effectively uncapped message/char limits (the
    // measured tokenize budget is authoritative), and the page honours them.
    assert.equal(await page.evaluate(() => contextFor('x'.repeat(600001)).at(-1).content.length), 600001);
    assert.equal(await page.evaluate(() => chatConfig.max_messages), 100000);
    assert(await page.locator('#input').isVisible(), 'composer is present');
    assert(await page.locator('#send').isVisible(), 'send button is present');

    // Settings: Creativity applies as soon as it changes (no Save button), persists, and API tab works.
    await open('Settings');
    const creativity = frame.getByLabel('Creativity');
    await creativity.fill('0.37');
    await creativity.blur();
    await page.waitForTimeout(150);
    await frame.getByRole('tab', {name: 'API', exact: true}).click();
    await frame.getByText('Connection details', {exact: true}).waitFor();
    await page.locator('#mclose').click();
    await modal.waitFor({state: 'hidden'});
    await open('Settings');
    assert.equal(await frame.getByLabel('Creativity').inputValue(), '0.37', 'Creativity persisted');
    await page.locator('#mclose').click();
    await modal.waitFor({state: 'hidden'});

    // A read-only panel renders its content.
    await open('Status');
    await frame.locator('h2, h3, .fact, .item, pre').first().waitFor();
    await page.locator('#mclose').click();
    await modal.waitFor({state: 'hidden'});

    // Team studio opens cleanly directly from the simplified menu (clutter tabs & Advanced drawer removed).
    await open('Team studio');
    await frame.locator('#rosterTitle').waitFor();
    await page.locator('#mclose').click();
    await modal.waitFor({state: 'hidden'});

    // Send a message with a text + image attachment; the reply streams in.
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
    assert.equal(sent.temperature, 0.37, 'the saved Creativity reaches the stream request');
    assert.match(sent.messages.at(-1).content, /Browser attachment content/);
    assert.equal(await composer.inputValue(), '', 'composer clears after send');

    // A second turn keeps the conversation.
    await composer.fill('Continue');
    await composer.press('Enter');
    await page.getByText('Conversation retained.', {exact: true}).waitFor();

    // Typing / opens the slash-command list automatically and runs a command.
    await composer.fill('/');
    // Each row's accessible name is its command plus its description ("/help List every server command").
    await page.locator('#commands').getByRole('button', {name: /^\/help\b/}).click();
    assert.equal((await composer.inputValue()).trim(), '/help');
    await composer.press('Enter');
    await page.locator('.turn.assistant').last().waitFor();

    // Reload, reopen the saved chat, and confirm the conversation is restored (not duplicated).
    await Promise.all([page.waitForResponse(res => res.url().endsWith('/api/user/me')), page.reload()]);
    await open('Chats');
    await frame.locator('.chat-row button').first().click();  // the row's first button opens the chat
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
