/* Two independent browser contexts with no signaling server or STUN/TURN. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const http = require('node:http');
const {chromium} = require('playwright');

async function run() {
  const moduleJS = await fs.readFile(path.resolve(__dirname, '../../playground/file-transfer/manual-pair.js'));
  const server = http.createServer((req, res) => {
    if (req.url === '/manual-pair.js') return res.writeHead(200, {'Content-Type': 'text/javascript'}).end(moduleJS);
    res.writeHead(200, {'Content-Type': 'text/html; charset=utf-8'}).end('<!doctype html><script src="/manual-pair.js"></script>');
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const browser = await chromium.launch({headless: true, executablePath: process.env.CHROMIUM_PATH || undefined});
  try {
    const url = `http://127.0.0.1:${server.address().port}`;
    const pages = await Promise.all([browser.newPage(), browser.newPage()]);
    for (const page of pages) {
      await page.route('**/*', route => new URL(route.request().url()).origin === url ? route.continue() : route.abort());
      await page.addInitScript(() => {
        window.WebSocket = class {constructor() { throw new Error('Public signaling unavailable in this test'); }};
        window.observe = pair => {
          window.pair = pair; window.packets = []; window.pairClosed = false;
          pair.conn.on('close', () => { window.pairClosed = true; });
          pair.conn.on('data', data => window.packets.push(typeof data === 'string' ? data : Array.from(new Uint8Array(data))));
        };
      });
      await page.goto(url);
    }
    const [host, guest] = pages;
    const invitation = await host.evaluate(async () => {
      observe(FileBridgeManual.create({iceServers: []}));
      return pair.description();
    });
    assert.ok(invitation.startsWith('FB1-I.'));
    console.log('PASS manual invitation with local candidates');
    assert.equal(await host.evaluate(() => pair.description()), invitation);
    await assert.rejects(guest.evaluate(() => FileBridgeManual.join({}, 'bad input')), /邀请/);
    await assert.rejects(guest.evaluate(() => FileBridgeManual.join({}, 'x'.repeat(65537))), /邀请/);
    const answer = await guest.evaluate(async offer => {
      observe(FileBridgeManual.join({iceServers: []}, offer));
      return pair.description();
    }, invitation);
    assert.ok(answer.startsWith('FB1-R.'));
    console.log('PASS manual answer');
    assert.equal(await host.evaluate(() => pair.code), await guest.evaluate(() => pair.code));
    assert.match(await host.evaluate(() => pair.code), /^[A-HJ-NP-Z2-9]{16}$/);
    await assert.rejects(host.evaluate(text => pair.applyAnswer(text), invitation), /回执/);
    const wrong = JSON.parse(Buffer.from(answer.slice(6), 'base64url').toString());
    wrong.id = '0'.repeat(32);
    const wrongAnswer = 'FB1-R.' + Buffer.from(JSON.stringify(wrong)).toString('base64url');
    await assert.rejects(host.evaluate(text => pair.applyAnswer(text), wrongAnswer), /不匹配/);
    await host.evaluate(text => pair.applyAnswer(text), answer);
    await Promise.all(pages.map(p => p.waitForFunction(() => pair.conn.open)));
    console.log('PASS real data channel opened');
    await assert.rejects(host.evaluate(text => pair.applyAnswer(text), answer), /一次/);
    const bytes = Array.from({length: 16392}, (_, i) => i % 251);
    await host.evaluate(buffer => pair.conn.send(Uint8Array.from(buffer).buffer), bytes);
    await guest.evaluate(() => pair.conn.send('收到文件了吗？'));
    await Promise.all(pages.map(p => p.waitForFunction(() => packets.length === 1)));
    assert.deepEqual(await guest.evaluate(() => packets[0]), bytes);
    assert.equal(await host.evaluate(() => packets[0]), '收到文件了吗？');
    console.log('PASS both payloads received');
    await guest.evaluate(() => pair.close());
    await host.waitForFunction(() => pairClosed && !pair.conn.open);
    console.log('PASS remote close');
    await assert.rejects(guest.evaluate(() => pair.description()), /结束/);
    await host.evaluate(async () => {
      const pending = FileBridgeManual.create({iceServers: []});
      const promise = pending.description(); pending.close();
      let failed = false;
      try { await promise; } catch { failed = true; }
      if (!failed || pending.conn.peerConnection.connectionState !== 'closed') throw new Error('Cancellation left an active connection');
    });
    console.log('PASS manual offer/answer in independent browser contexts, public signaling blocked, text + binary exact, wrong-answer retry, cancellation and remote close');
  } finally {
    await browser.close(); server.close();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
