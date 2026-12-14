// Use the original encrypted MP4 for both progressive and whole-chapter playback.
// Only the encrypted packing map is new. It contains no video or audio samples.
window.createChristmasStreams = function (decode, decryptBlob) {
  'use strict';
  const mime = 'video/mp4; codecs="avc1.64001f, mp4a.40.2"';
  const Source = [window.MediaSource, window.ManagedMediaSource].find(s => s?.isTypeSupported?.(mime));
  if (!Source || !window.DecompressionStream) return null;
  const subtle = window.crypto.subtle;
  const saveData = window.navigator?.connection?.saveData;
  // The two existing deployments carry identical ciphertext. Never forward a
  // letter, code, token, referrer or cookie to the other site.
  const mirror = window.location?.origin + '/' === 'https://volodymyr.cn/'
    ? 'https://Volodymyr2580.github.io/playground/christmas/' : '';
  let preferred = '';
  let probing = false;
  const routes = new EventTarget();

  // Race a slow transfer only when playback needs it. Time the entire body,
  // not just the response headers. Only a verified result can win the race.
  async function transfer(file, signal, read, urgent) {
    const primary = preferred;
    const alternative = primary ? '' : mirror;
    const controller = new AbortController();
    const cancel = () => controller.abort();
    if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError');
    signal?.addEventListener('abort', cancel, { once: true });
    let timer, racing = false;
    const deadline = setTimeout(cancel, 18000);
    const attempt = async root => {
      const result = await read(root + file, controller.signal);
      if (controller.signal.aborted) throw new DOMException('Cancelled', 'AbortError');
      if (root !== primary && root !== preferred) {
        preferred = root;
        routes.dispatchEvent(new Event('change'));
      }
      return result;
    };
    try {
      const first = attempt(primary);
      if (!mirror) return await first;
      const second = new Promise((resolve, reject) => {
        let started = false;
        const start = () => {
          if (started || controller.signal.aborted) return;
          started = true;
          resolve(attempt(alternative));
        };
        first.catch(start);
        controller.signal.addEventListener('abort', () => reject(new DOMException('Cancelled', 'AbortError')), { once: true });
        if (!saveData) {
          // Adjacent parts may already be queued on the slow route. Give
          // them the same chance to recover as soon as the probe succeeds.
          routes.addEventListener('change', start, { signal: controller.signal });
          timer = setTimeout(() => {
            if (started || probing) return;
            probing = racing = true;
            start();
          }, urgent ? 1800 : 5500);
        }
      });
      return await Promise.any([first, second]);
    } finally {
      if (racing) probing = false;
      clearTimeout(timer);
      clearTimeout(deadline);
      signal?.removeEventListener('abort', cancel);
      cancel();
    }
  }

  async function readPart(info, key, i, signal, priority, urgent = true) {
    const part = info.segments[i];
    const from = 16 + part.start;
    const to = 16 + part.end - 1;
    const range = 'bytes=' + from + '-' + to;
    const bytes = await transfer(info.file, signal, async (url, request) => {
      const res = await fetch(url, {
        signal: request, priority, headers: { Range: range }, credentials: 'omit', referrerPolicy: 'no-referrer',
      });
      if (res.status === 200 && !mirror) {
        // A single host may not support ranges. Reuse its response through
        // the regular whole-file verifier instead of making another GET.
        const whole = new Uint8Array(await res.arrayBuffer());
        if (whole.length !== info.size) throw new Error('Truncated chapter');
        return { whole };
      }
      const header = res.headers.get('Content-Range');
      // GitHub Pages hides Content-Range on cross-origin requests. Enforce
      // status, exact length and the authenticated digest on BOTH routes.
      if (res.status !== 206 || (!(res.type === 'cors' && header === null) &&
          header !== 'bytes ' + from + '-' + to + '/' + info.size)) {
        res.body?.cancel().catch(() => {});
        throw new Error('Byte ranges unavailable');
      }
      const data = new Uint8Array(await res.arrayBuffer());
      const expected = decode(part.hash);
      const hash = new Uint8Array(await subtle.digest('SHA-256', data));
      if (data.length !== to - from + 1 || !hash.every((b, j) => b === expected[j])) {
        throw new Error('Invalid media fragment');
      }
      return data;
    }, urgent);
    if (bytes.whole) return bytes;
    const counter = decode(info.iv);
    new DataView(counter.buffer).setUint32(12, part.start / 16);
    const plain = new Uint8Array(await subtle.decrypt({ name: 'AES-CTR', counter, length: 64 }, key, bytes));
    const header = decode(part.header);
    const segment = new Uint8Array(header.length + part.spans.reduce((n, span) => n + span[1], 0));
    segment.set(header);
    let offset = header.length;
    for (const [position, length] of part.spans) {
      const start = position - part.start;
      segment.set(plain.subarray(start, start + length), offset);
      offset += length;
    }
    return segment;
  }

  const indexes = new WeakMap();
  async function readIndex(clip, signal, priority) {
    if (indexes.has(clip)) return indexes.get(clip);
    const path = clip.vaultFile.replace(/^vault\//, 'stream/').replace(/\.vbin$/, '.json');
    const keys = decode(clip.keyB64);
    const compressed = await transfer(path, signal, async (url, request) => {
      const res = await fetch(url, {
        signal: request, priority, credentials: 'omit', referrerPolicy: 'no-referrer',
      });
      if (!res.ok) throw new Error('No stream index');
      return decryptBlob(keys.slice(0, 32), keys.slice(32), decode(await res.json()));
    }, true);
    const json = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
    const info = await new Response(json).json();
    if (info.file !== clip.vaultFile || !info.segments?.length) throw new Error('Stream mismatch');
    const key = await subtle.importKey('raw', keys.slice(0, 32), 'AES-CTR', false, ['decrypt']);
    const result = { info, key };
    indexes.set(clip, result);
    return result;
  }

  async function prepare(clip, signal, priority = 'auto') {
    const { info, key } = await readIndex(clip, signal, priority);
    if (signal.aborted) return null;
    const first = await readPart(info, key, 0, signal, priority);
    return { info, key, first };
  }

  function attach(video, clip, signal, prepared, fallback) {
    const source = new Source();
    const url = URL.createObjectURL(source);
    const events = { signal };
    const remote = video.disableRemotePlayback;
    if (Source === window.ManagedMediaSource) video.disableRemotePlayback = true;
    let buffer, plan, appending;
    const downloads = new Map();
    let failed = false;
    const requested = new Set();
    const fail = result => {
      if (failed || signal.aborted) return;
      failed = true;
      fallback(result?.whole);
    };
    // Only detect a browser that never opens MediaSource. Network requests
    // have their own deadline; don't restart a stalled stream as a 35 MB GET.
    const watchdog = setTimeout(fail, 18000);
    function cancelDownloads() {
      for (const job of downloads.values()) job.controller.abort();
      downloads.clear();
      appending = null;
    }
    signal.addEventListener('abort', () => {
      clearTimeout(watchdog);
      cancelDownloads();
      if (Source === window.ManagedMediaSource) video.disableRemotePlayback = remote;
      URL.revokeObjectURL(url);
    }, { once: true });

    function segmentAt(ms) {
      const after = plan.info.segments.findIndex(s => s.t > ms);
      return Math.max(0, (after < 0 ? plan.info.segments.length : after) - 1);
    }

    function download(index, urgent) {
      const controller = new AbortController();
      const pending = index === 0 && plan.first
        ? plan.first
        : readPart(plan.info, plan.key, index, controller.signal, 'auto', urgent).catch(() => null);
      if (index === 0) plan.first = null;
      downloads.set(index, { controller, pending });
    }

    // Absorb bursts of slow network by banking up to 45 s during playback.
    // Keep memory bounded, append in order and stop growing the queue on pause.
    async function pump() {
      if (signal.aborted || failed || !buffer || buffer.updating || appending || source.readyState === 'closed') return;
      const parts = plan.info.segments;
      const now = video.currentTime * 1000;
      let i = segmentAt(now);
      while (requested.has(i)) i++;
      if (i >= parts.length) {
        if (source.readyState === 'open') source.endOfStream();
        return;
      }
      const limit = now + (video.paused ? 250 : saveData ? 9000 : 45000);
      if (parts[i].t > limit) return;
      const slots = video.paused || saveData ? 1 : 3;
      for (let n = i; n < i + slots && parts[n]?.t <= limit; n++) {
        if (!downloads.has(n) && !requested.has(n)) download(n, parts[n].t < now + 10000);
        if (downloads.get(n)?.pending.whole) break;
      }
      const job = downloads.get(i);
      appending = job;
      try {
        let data = await job.pending;
        if (job.controller.signal.aborted) return;
        if (!data) data = await readPart(plan.info, plan.key, i, job.controller.signal, 'auto');
        if (job.controller.signal.aborted || signal.aborted) return;
        if (data.whole) return fail(data);
        requested.add(i);
        buffer.appendBuffer(data);
      } catch {
        if (!job.controller.signal.aborted) fail();
      } finally {
        if (job === appending) {
          downloads.delete(i);
          appending = null;
        }
      }
    }

    function seek() {
      if (!buffer || signal.aborted) return;
      const i = segmentAt(video.currentTime * 1000);
      // A waiting event can already have started the seek target.
      if (downloads.get(i) === appending && appending) return;
      cancelDownloads();
      // WebKit may evict a range when a phone is short on memory.
      const ranges = buffer.buffered;
      let present = false;
      for (let j = 0; j < ranges.length; j++) {
        if (ranges.start(j) <= video.currentTime && ranges.end(j) >= video.currentTime) present = true;
      }
      if (!present && !buffer.updating) {
        requested.delete(i);
        requested.delete(i + 1);
      }
      pump();
    }

    source.addEventListener('sourceopen', async () => {
      clearTimeout(watchdog);
      try {
        plan = await prepared;
        if (signal.aborted) return;
        if (!plan) return fail();
        buffer = source.addSourceBuffer(mime);
        source.duration = clip.duration / 1000;
        buffer.addEventListener('error', fail, events);
        buffer.addEventListener('updateend', pump, events);
        // Keep the list consistent if the browser reclaims buffered media.
        buffer.addEventListener('bufferedchange', event => {
          const removed = event.removedRanges;
          for (let j = 0; j < removed.length; j++) {
            for (const i of requested) {
              const t = plan.info.segments[i].t / 1000;
              if (removed.start(j) <= t && t < removed.end(j)) requested.delete(i);
            }
          }
        }, events);
        buffer.appendBuffer(decode(plan.info.init));
      } catch {
        fail();
      }
    }, { once: true, signal });
    for (const name of ['play', 'timeupdate', 'waiting', 'seeked']) video.addEventListener(name, pump, events);
    video.addEventListener('seeking', seek, events);
    video.addEventListener('error', fail, events);
    video.src = url;
    video.load();
  }

  return { prepare, attach };
};
