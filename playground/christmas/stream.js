// Use the original encrypted MP4 for both progressive and whole-chapter playback.
// Only the encrypted packing map is new. It contains no video or audio samples.
window.createChristmasStreams = function (decode, decryptBlob) {
  'use strict';
  const mime = 'video/mp4; codecs="avc1.64001f, mp4a.40.2"';
  const Source = [window.MediaSource, window.ManagedMediaSource].find(s => s?.isTypeSupported?.(mime));
  if (!Source || !window.DecompressionStream) return null;
  const subtle = window.crypto.subtle;

  async function readPart(info, key, i, signal, priority) {
    const part = info.segments[i];
    const from = 16 + part.start;
    const to = 16 + part.end - 1;
    const range = 'bytes=' + from + '-' + to;
    const res = await fetch(info.file, { signal, priority, headers: { Range: range } });
    if (res.status === 200) {
      // A host can ignore Range and send the entire authenticated chapter.
      // Reuse it through the regular full-file verifier without another GET.
      const whole = new Uint8Array(await res.arrayBuffer());
      if (whole.length !== info.size) throw new Error('Truncated chapter');
      return { whole };
    }
    if (res.status !== 206 || res.headers.get('Content-Range') !==
        'bytes ' + from + '-' + to + '/' + info.size) {
      res.body?.cancel().catch(() => {});
      throw new Error('Byte ranges unavailable');
    }
    const bytes = new Uint8Array(await res.arrayBuffer());
    // The digest comes from the already HMAC-verified map. Never decrypt or
    // submit a partial response to the decoder until its digest matches.
    const expected = decode(part.hash);
    const hash = new Uint8Array(await subtle.digest('SHA-256', bytes));
    if (bytes.length !== to - from + 1 || !hash.every((b, j) => b === expected[j])) {
      throw new Error('Invalid media fragment');
    }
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

  async function readIndex(clip, signal, priority) {
    const path = clip.vaultFile.replace(/^vault\//, 'stream/').replace(/\.vbin$/, '.json');
    const res = await fetch(path, { signal, priority });
    if (!res.ok) throw new Error('No stream index');
    const keys = decode(clip.keyB64);
    const encrypted = decode(await res.json());
    const compressed = await decryptBlob(keys.slice(0, 32), keys.slice(32), encrypted);
    const json = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
    const info = await new Response(json).json();
    if (info.file !== clip.vaultFile || !info.segments?.length) throw new Error('Stream mismatch');
    const key = await subtle.importKey('raw', keys.slice(0, 32), 'AES-CTR', false, ['decrypt']);
    return { info, key };
  }

  // The small intro map can arrive during reading. No media bytes yet.
  let intro;
  function warmIndex(clip, signal) {
    intro = { clip, pending: readIndex(clip, signal, 'low').catch(() => null) };
  }

  async function prepare(clip, signal, priority = 'auto') {
    const cached = intro?.clip === clip && await intro.pending;
    if (signal.aborted) return null;
    const { info, key } = cached || await readIndex(clip, signal, priority);
    const first = await readPart(info, key, 0, signal, priority);
    return { info, key, first };
  }

  function attach(video, clip, signal, prepared, fallback) {
    const source = new Source();
    const url = URL.createObjectURL(source);
    const events = { signal };
    const remote = video.disableRemotePlayback;
    if (Source === window.ManagedMediaSource) video.disableRemotePlayback = true;
    let buffer, plan, inFlight, ahead;
    let failed = false;
    const requested = new Set();
    const fail = result => {
      if (failed || signal.aborted) return;
      failed = true;
      fallback(result?.whole);
    };
    let watchdog;
    const watch = () => {
      clearTimeout(watchdog);
      watchdog = setTimeout(fail, 18000);
    };
    watch();
    signal.addEventListener('abort', () => {
      clearTimeout(watchdog);
      inFlight?.controller.abort();
      ahead?.controller.abort();
      if (Source === window.ManagedMediaSource) video.disableRemotePlayback = remote;
      URL.revokeObjectURL(url);
    }, { once: true });

    function segmentAt(ms) {
      const after = plan.info.segments.findIndex(s => s.t > ms);
      return (after < 0 ? plan.info.segments.length : after) - 1;
    }

    function download(index) {
      const controller = new AbortController();
      const pending = readPart(plan.info, plan.key, index, controller.signal, 'auto').catch(() => null);
      return { index, controller, pending };
    }

    // Allow two concurrent reads while playing, but always append in order.
    // A seek starts at the target keyframe without filling earlier gaps.
    async function pump() {
      if (signal.aborted || failed || !buffer || buffer.updating || inFlight || source.readyState === 'closed') return;
      const parts = plan.info.segments;
      const now = video.currentTime * 1000;
      let i = segmentAt(now);
      while (requested.has(i)) i++;
      if (i >= parts.length) {
        if (source.readyState === 'open') source.endOfStream();
        return;
      }
      if (parts[i].t > now + (video.paused ? 250 : 15000)) return;
      if (ahead && ahead.index !== i) ahead.controller.abort();
      if (i === 0 && plan.first) {
        inFlight = { index: 0, controller: new AbortController(), pending: plan.first };
        plan.first = null;
      } else {
        inFlight = ahead?.index === i ? ahead : download(i);
      }
      ahead = null;
      const job = inFlight;
      watch();
      try {
        if (!video.paused && !job.pending.whole && !requested.has(i + 1) && parts[i + 1]?.t <= now + 15000) {
          ahead = download(i + 1);
        }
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
        if (job === inFlight) {
          inFlight = null;
          clearTimeout(watchdog);
        }
      }
    }

    function seek() {
      if (!buffer || signal.aborted) return;
      const i = segmentAt(video.currentTime * 1000);
      // A waiting event can already have started the seek target.
      if (inFlight?.index === i) return;
      if (ahead && ahead.index !== i) {
        ahead.controller.abort();
        ahead = null;
      }
      if (inFlight) {
        inFlight.controller.abort();
        inFlight = null;
        clearTimeout(watchdog);
      }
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

  return { prepare, attach, warmIndex };
};
