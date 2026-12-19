(() => {
  'use strict';

  const pick = (id) => document.getElementById(id);
  const scene = document.querySelector('.scene');
  const artwork = pick('post-office');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const mail = pick('mail');
  const sealed = pick('sealed');
  const envelope = pick('break-seal');
  const letterWrap = pick('letter-wrap');
  const letter = pick('letter');
  const greeting = pick('letter-greeting');
  const letterBody = pick('letter-body');
  const letterSignature = pick('letter-signature');
  const letterFootnote = pick('letter-footnote');
  const letterDate = pick('letter-date');
  const letterVideoWrap = pick('letter-video-wrap');
  const letterVideoCaption = pick('letter-video-caption');
  const letterVideoStatus = pick('letter-video-status');
  const letterVideoFrame = pick('letter-video-frame');
  const letterVideo = pick('letter-video');
  const quill = pick('quill-pen');
  const fontCycleBtn = pick('cycle-font');
  const skipBtn = pick('skip-writing');
  const scrollHint = pick('scroll-hint');
  const replayBtn = pick('replay-writing');
  const postboxHotspot = pick('postbox-hotspot');
  const pickupDialog = pick('pickup-dialog');
  const pickupForm = pick('pickup');
  const pickupFields = pick('pickup-fields');
  const code = pick('pickup-code');
  const status = pick('pickup-status');
  const bgm = pick('bgm');
  const bgmToggle = pick('bgm-toggle');
  const bgmLabel = bgmToggle ? bgmToggle.querySelector('.bgm-label') : null;

  let delivery;
  let openTimers = [];
  let isOpening = false;
  let writeRaf = 0;
  let writeChars = [];
  let writeIndex = 0;
  let isWriting = false;
  let currentVideo = null;
  let chapterPlayer = null;
  let activeVideoObjectUrl = null;
  let videoDecryptGeneration = 0;
  let attachmentRequest;
  let userScrolledLetter = false;
  let vaultIndexCache = null;
  let attempt = 0;
  const trialMode = new URLSearchParams(location.search).has('trial');
  if (trialMode) {
    // Trial passphrases may need a Chinese keyboard on mobile.
    code.type = 'text';
    code.autocomplete = 'off';
    document.querySelector('.tree-link').href = 'invite/' + location.search + location.hash;
  }

  // Background music playlist (Anson Seabra - 2-track loop)
  const bgmTracks = [
    { src: 'audio/once-upon-a-christmas-eve.m4a', title: 'Once Upon a Christmas Eve' },
    { src: 'audio/christmas-list.m4a', title: 'Christmas List' },
  ];
  let currentTrackIndex = 0;
  const TARGET_BGM_VOLUME = 0.45;
  let bgmFadeRaf = 0;
  let userPausedBgm = false;
  let bgmPausedForVideo = false;

  function normalizeCode(value) {
    return (value || '').trim().normalize('NFKC').toUpperCase().replace(/[\s-]+/g, '');
  }

  function b64ToBytes(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) {
      bytes[i] = bin.charCodeAt(i);
    }
    return bytes;
  }

  function bytesToHex(bytes) {
    let hex = '';
    for (let i = 0; i < bytes.length; i += 1) {
      hex += bytes[i].toString(16).padStart(2, '0');
    }
    return hex;
  }

  async function deriveSlotKeys(normCode, saltB64, iterations) {
    const subtle = window.crypto && window.crypto.subtle;
    if (!subtle) {
      throw new Error('Secure context required for encrypted letters.');
    }
    const enc = new TextEncoder();
    const secretBytes = enc.encode(normCode);
    const baseKey = await subtle.importKey('raw', secretBytes, 'PBKDF2', false, ['deriveBits']);
    const bits = await subtle.deriveBits(
      {
        name: 'PBKDF2',
        salt: b64ToBytes(saltB64),
        iterations,
        hash: 'SHA-256',
      },
      baseKey,
      96 * 8
    );
    const dk = new Uint8Array(bits);
    const tagDigest = new Uint8Array(await subtle.digest('SHA-256', dk.slice(0, 32)));
    return {
      tag: bytesToHex(tagDigest).slice(0, 32),
      encKey: dk.slice(32, 64),
      macKey: dk.slice(64, 96),
    };
  }

  async function decryptBlob(encKeyBytes, macKeyBytes, encryptedBytes) {
    const subtle = window.crypto.subtle;
    if (encryptedBytes.length < 48) {
      throw new Error('Corrupted encrypted payload.');
    }
    const iv = encryptedBytes.slice(0, 16);
    const macOffset = encryptedBytes.length - 32;
    const dataToVerify = encryptedBytes.subarray(0, macOffset);
    const ciphertext = encryptedBytes.subarray(16, macOffset);
    const mac = encryptedBytes.slice(macOffset);

    const macKey = await subtle.importKey(
      'raw',
      macKeyBytes,
      { name: 'HMAC', hash: 'SHA-256' },
      false,
      ['verify']
    );
    const valid = await subtle.verify('HMAC', macKey, mac, dataToVerify);
    if (!valid) {
      throw new Error('Authentication failed.');
    }

    const encKey = await subtle.importKey('raw', encKeyBytes, 'AES-CTR', false, ['decrypt']);
    const plaintextBuf = await subtle.decrypt(
      { name: 'AES-CTR', counter: iv, length: 64 },
      encKey,
      ciphertext
    );
    return new Uint8Array(plaintextBuf);
  }

  function loadVaultIndex() {
    // Share the in-flight request with Open, including a very quick paste.
    if (!vaultIndexCache) {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 12000);
      vaultIndexCache = fetch('vault/index.json', { cache: 'no-store', signal: controller.signal })
        .then(res => {
          if (!res.ok) throw new Error('Failed to load vault index.');
          return res.json();
        }).finally(() => clearTimeout(timeout)).catch(err => {
          vaultIndexCache = null;
          throw err;
        });
    }
    return vaultIndexCache;
  }

  async function unlockVaultLetter(rawCode, deferVideo = false) {
    const index = await loadVaultIndex();
    if (!index || !Array.isArray(index.slots) || !index.slots.length) {
      throw new Error('Invalid vault index');
    }
    const normCode = normalizeCode(rawCode);
    const { tag, encKey, macKey } = await deriveSlotKeys(
      normCode,
      index.saltB64,
      index.iterations || 120000
    );
    const slot = index.slots.find((entry) => entry.tag === tag);
    if (!slot) return null;

    const slotPlain = await decryptBlob(encKey, macKey, b64ToBytes(slot.payload));
    const slotInfo = JSON.parse(new TextDecoder().decode(slotPlain));
    async function readPacket(signal) {
      const res = await fetch(slotInfo.letterFile, { signal, cache: 'no-store', priority: deferVideo && slotInfo.message ? 'low' : 'auto' });
      if (!res.ok) throw new Error('Failed to load encrypted letter.');
      const key = b64ToBytes(slotInfo.letterKeyB64);
      const plain = await decryptBlob(key.slice(0, 32), key.slice(32), new Uint8Array(await res.arrayBuffer()));
      return JSON.parse(new TextDecoder().decode(plain));
    }
    if (deferVideo && slotInfo.message) {
      return {
        ...slotInfo.message,
        replyTicket: slotInfo.replyTicket,
        video: slotInfo.hasVideo ? { resolve: async signal => (await readPacket(signal)).video } : null,
      };
    }
    const { video, ...message } = await readPacket();
    return { ...message, replyTicket: slotInfo.replyTicket, video };
  }

  function syncBgmUi(playing) {
    if (!bgmToggle) return;
    const track = bgmTracks[currentTrackIndex];
    bgmToggle.classList.toggle('is-playing', playing);
    bgmToggle.setAttribute('aria-pressed', playing ? 'true' : 'false');
    bgmToggle.title = `${playing ? 'Now playing' : 'Play'}: ${track.title} — Anson Seabra`;
    if (bgmLabel) bgmLabel.textContent = playing ? 'Playing' : 'Music';
  }

  function fadeBgmVolume(from, to, durationMs, onDone) {
    cancelAnimationFrame(bgmFadeRaf);
    if (!bgm) return;
    const start = performance.now();
    bgm.volume = from;
    function step(now) {
      const progress = Math.max(0, Math.min(1, (now - start) / durationMs));
      bgm.volume = from + (to - from) * progress;
      if (progress < 1) {
        bgmFadeRaf = requestAnimationFrame(step);
      } else {
        bgmFadeRaf = 0;
        if (onDone) onDone();
      }
    }
    bgmFadeRaf = requestAnimationFrame(step);
  }

  function startBgm() {
    if (!bgm || userPausedBgm || bgmPausedForVideo) return;
    if (!bgm.paused) {
      fadeBgmVolume(bgm.volume, TARGET_BGM_VOLUME, 320);
      syncBgmUi(true);
      return;
    }
    bgm.volume = 0;
    const promise = bgm.play();
    if (promise && typeof promise.then === 'function') {
      promise.then(() => {
        if (bgmPausedForVideo || userPausedBgm) return;
        syncBgmUi(true);
        fadeBgmVolume(0, TARGET_BGM_VOLUME, 1400);
      }).catch(() => {
        syncBgmUi(false);
      });
    } else {
      syncBgmUi(true);
      fadeBgmVolume(0, TARGET_BGM_VOLUME, 1400);
    }
  }

  function pauseBgm() {
    if (!bgm) return;
    syncBgmUi(false);
    if (bgm.paused) return;
    fadeBgmVolume(bgm.volume, 0, 320, () => {
      bgm.pause();
    });
  }

  if (bgmToggle && bgm) {
    bgm.addEventListener('ended', () => {
      if (userPausedBgm || bgmPausedForVideo) return;
      currentTrackIndex = (currentTrackIndex + 1) % bgmTracks.length;
      bgm.src = bgmTracks[currentTrackIndex].src;
      bgm.load();
      startBgm();
    });

    bgmToggle.addEventListener('click', (event) => {
      event.stopPropagation();
      if (bgm.paused) {
        userPausedBgm = false;
        startBgm();
      } else {
        userPausedBgm = true;
        pauseBgm();
      }
    });

    const unlockBgm = () => {
      if (!userPausedBgm && bgm.paused) startBgm();
    };
    window.addEventListener('pointerdown', unlockBgm, { once: true, passive: true });
    window.addEventListener('keydown', unlockBgm, { once: true, passive: true });
  }

  // Fractions are measured in the original images, before object-fit crops them.
  function artPoint(feature) {
    const portrait = artwork.currentSrc.includes('portrait');
    const coordinates = portrait
      ? { slot: [.746, .798], lamp: [.48, .637] }
      : { slot: [.831, .617], lamp: [.664, .290] };
    const [x, y] = coordinates[feature];
    const rect = artwork.getBoundingClientRect();
    if (!artwork.naturalWidth || !rect.width || !rect.height) return null;
    const zoom = Math.max(rect.width / artwork.naturalWidth, rect.height / artwork.naturalHeight);
    const width = artwork.naturalWidth * zoom;
    const height = artwork.naturalHeight * zoom;
    return {
      x: rect.left + (rect.width - width) * (portrait ? .5 : 1) + width * x,
      y: rect.top + (rect.height - height) * (portrait ? 0 : .5) + height * y,
      width,
    };
  }

  function placeSceneDetails() {
    const lamp = artPoint('lamp');
    if (!lamp) return;
    const rect = scene.getBoundingClientRect();
    const element = pick('lantern');
    element.style.setProperty('--lamp-x', (lamp.x - rect.left) + 'px');
    element.style.setProperty('--lamp-y', (lamp.y - rect.top) + 'px');
    const slot = artPoint('slot');
    const waiting = pick('waiting-letter');
    const portrait = artwork.currentSrc.includes('portrait');
    const slotX = (slot.x - rect.left) + 'px';
    const slotY = (slot.y - rect.top) + 'px';
    waiting.style.setProperty('--slot-x', slotX);
    waiting.style.setProperty('--slot-y', slotY);
    waiting.style.setProperty('--slot-letter-width', slot.width * (portrait ? .075 : .047) + 'px');
    if (postboxHotspot) {
      postboxHotspot.style.setProperty('--slot-x', slotX);
      postboxHotspot.style.setProperty('--slot-y', slotY);
      const boxWidth = Math.max(76, Math.min(180, slot.width * (portrait ? .24 : .135)));
      postboxHotspot.style.setProperty('--postbox-w', boxWidth.toFixed(1) + 'px');
      postboxHotspot.style.setProperty('--postbox-h', (boxWidth * 1.65).toFixed(1) + 'px');
    }
  }

  function deliver() {
    if (motion.matches || typeof envelope.animate !== 'function') return;
    const slot = artPoint('slot');
    const rect = envelope.getBoundingClientRect();
    const visibleSlot = slot && slot.x > 0 && slot.x < innerWidth && slot.y > 0 && slot.y < innerHeight;
    const x = visibleSlot ? slot.x - (rect.left + rect.width / 2) : 0;
    const y = visibleSlot ? slot.y - (rect.top + rect.height / 2) : 42;
    delivery = envelope.animate([
      { transform: `translate(${x}px, ${y - 5}px) rotate(-8deg) scale(.18)`, clipPath: 'inset(85% 0 0)', opacity: 0 },
      { transform: `translate(${x * .94}px, ${y + 9}px) rotate(-11deg) scale(.25)`, clipPath: 'inset(0)', opacity: 1, offset: .24 },
      { transform: 'translate(0, 0) rotate(0) scale(1)', clipPath: 'inset(0)', opacity: 1 },
    ], { duration: 820, easing: 'cubic-bezier(.24,.66,.28,1)' });
  }

  function clearOpenTimers() {
    for (const id of openTimers) clearTimeout(id);
    openTimers = [];
    isOpening = false;
    sealed.classList.remove('is-opening', 'is-exiting');
    envelope.classList.remove('is-opening');
  }

  function stopWriting() {
    cancelAnimationFrame(writeRaf);
    writeRaf = 0;
    isWriting = false;
  }

  function appendCharSpans(container, text, targetList) {
    for (const ch of Array.from(text)) {
      const span = document.createElement('span');
      span.className = 'ink-char';
      span.textContent = ch;
      container.appendChild(span);
      targetList.push({ el: span, ch });
    }
  }

  const replyPaper = pick('reply-paper');
  const replyForm = pick('reply-form');
  const replyName = pick('reply-name');
  const replyBody = pick('reply-body');
  const replyButton = replyForm.querySelector('button');
  const replyStatus = pick('reply-status');
  let replyTicket = '';
  let sending = null;

  function setSending(active) {
    replyName.disabled = replyBody.disabled = replyButton.disabled = active;
    replyButton.querySelector('span').textContent = active ? '投递中…' : '寄出回信';
  }

  function resetReply(ticket = '') {
    sending?.abort();
    sending = null;
    replyTicket = ticket;
    replyPaper.hidden = true;
    replyForm.hidden = false;
    replyForm.reset();
    setSending(false);
    replyStatus.textContent = '';
    pick('reply-count').textContent = '0 / 600';
  }

  replyForm.addEventListener('input', () => {
    pick('reply-count').textContent = replyBody.value.length + ' / 600';
    replyStatus.textContent = '';
  });
  replyForm.addEventListener('submit', async event => {
    event.preventDefault();
    if (sending || !replyTicket || replyPaper.hidden || replyForm.hidden || !mail.open) return;
    const body = replyBody.value.trim();
    if (!body) {
      replyStatus.textContent = '写点什么再寄出吧。';
      replyBody.focus();
      return;
    }
    const request = new AbortController();
    sending = request;
    const timer = setTimeout(() => request.abort(), 15000);
    setSending(true);
    replyStatus.textContent = '';
    try {
      const response = await fetch('https://volodymyr.cn/api/guestbook/christmas', {
        method: 'POST', credentials: 'omit', redirect: 'error', referrerPolicy: 'no-referrer',
        headers: { 'Content-Type': 'application/json' }, signal: request.signal,
        body: JSON.stringify({ ticket: replyTicket, private: true, nickname: replyName.value.trim(), body }),
      });
      if (!response.ok) throw response;
      const receipt = await response.json();
      if (sending !== request) return;
      if (!receipt.private || !receipt.accepted) throw response;
      replyForm.reset();
      replyForm.hidden = true;
      replyStatus.textContent = '回信已寄到我的私人信箱。谢谢你，圣诞快乐！';
    } catch (error) {
      if (sending !== request) return;
      replyStatus.textContent = error.status === 429 ? '投递太快了，请稍等一分钟再试。'
        : error.status === 400 ? '请检查署名和正文，去掉空白或特殊控制字符。'
        : '暂时无法确认投递结果。内容还在，请稍后重试。';
    } finally {
      clearTimeout(timer);
      if (sending === request) {
        sending = null;
        setSending(false);
        requestAnimationFrame(updateScrollHint);
      }
    }
  });

  function prepareLetterContent(letterData) {
    const chars = [];
    greeting.replaceChildren();
    appendCharSpans(greeting, letterData.greeting || '', chars);
    if (chars.length) chars[chars.length - 1].pauseAfter = 190;

    letterBody.replaceChildren();
    const paragraphs = Array.isArray(letterData.paragraphs) ? letterData.paragraphs : [];
    paragraphs.forEach((line, idx) => {
      const p = document.createElement('p');
      appendCharSpans(p, String(line), chars);
      if (chars.length) chars[chars.length - 1].pauseAfter = idx === paragraphs.length - 1 ? 190 : 150;
      letterBody.appendChild(p);
    });

    letterSignature.replaceChildren();
    const sigPrefix = letterData.signaturePrefix !== undefined ? String(letterData.signaturePrefix).trim() : 'Warm wishes,';
    const sigName = letterData.signatureName || 'Wenzhe';
    if (sigPrefix) {
      appendCharSpans(letterSignature, sigPrefix, chars);
      if (chars.length) chars[chars.length - 1].pauseAfter = 110;
      letterSignature.appendChild(document.createElement('br'));
    }
    const em = document.createElement('em');
    appendCharSpans(em, sigName, chars);
    if (chars.length) chars[chars.length - 1].pauseAfter = 130;
    letterSignature.appendChild(em);

    letterDate.replaceChildren();
    appendCharSpans(letterDate, letterData.date || 'Christmas 2026', chars);

    if (letterFootnote) {
      const noteText = (letterData.footnote || '').trim();
      letterFootnote.textContent = noteText;
      letterFootnote.classList.remove('is-visible');
      letterFootnote.hidden = true;
    }

    return chars;
  }

  function revealFootnote() {
    replyPaper.hidden = !replyTicket;
    if (!letterFootnote || !letterFootnote.textContent) return;
    letterFootnote.hidden = false;
    requestAnimationFrame(() => {
      letterFootnote.classList.add('is-visible');
    });
  }

  function revokeActiveVideoUrl() {
    if (activeVideoObjectUrl) {
      URL.revokeObjectURL(activeVideoObjectUrl);
      activeVideoObjectUrl = null;
    }
  }

  // Fetch bounded byte ranges so a network interruption only repeats one piece.
  // The full ciphertext still has to pass HMAC verification before any playback.
  async function fetchEncryptedVideo(file, signal, progress) {
    const chunk = 1024 * 1024;
    const options = { cache: 'no-store', signal };
    const range = (start, end) => fetch(file, {
      ...options, headers: { Range: `bytes=${start}-${end}` },
    });
    let first;
    try {
      first = await range(0, chunk - 1);
    } catch (err) {
      if (signal?.aborted) throw err;
      first = await fetch(file, options);
    }
    if (first.status === 200) return new Uint8Array(await first.arrayBuffer());
    const header = first.headers.get('Content-Range') || '';
    const total = Number(header.split('/')[1]);
    // Some webviews or static hosts ignore byte ranges or hide the range header.
    if (first.status !== 206 || !Number.isSafeInteger(total) || total < 48 || total > 128 * 1024 * 1024) {
      const res = await fetch(file, options);
      if (!res.ok) throw new Error('Video download failed');
      return new Uint8Array(await res.arrayBuffer());
    }

    const bytes = new Uint8Array(total);
    let received = 0;
    async function store(res, start, end) {
      if (res.status !== 206 || res.headers.get('Content-Range') !== `bytes ${start}-${end}/${total}`) {
        throw new Error('Unexpected video range');
      }
      const part = new Uint8Array(await res.arrayBuffer());
      if (part.length !== end - start + 1) throw new Error('Incomplete video range');
      bytes.set(part, start);
      received += part.length;
      progress?.(received, total);
    }
    let next = chunk;
    async function retrieve(start, initial) {
      const end = Math.min(start + chunk, total) - 1;
      for (let retry = 0; retry < 3; retry++) {
        try {
          const response = initial && !retry ? initial : await range(start, end);
          await store(response, start, end);
          return;
        } catch (err) {
          if (signal?.aborted || retry === 2) {
            next = total;
            throw err;
          }
        }
      }
    }
    await retrieve(0, first);
    async function worker() {
      while (next < total && !signal?.aborted) {
        const start = next;
        next += chunk;
        await retrieve(start);
      }
    }
    await Promise.all([worker(), worker(), worker()]);
    if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError');
    return bytes;
  }

  async function loadVideoClip(clip, signal, progress, received) {
    const encrypted = received || await fetchEncryptedVideo(clip.vaultFile, signal, progress);
    const key = b64ToBytes(clip.keyB64);
    const data = await decryptBlob(key.slice(0, 32), key.slice(32, 64), encrypted);
    return new Blob([data], { type: clip.mimeType || 'video/mp4' });
  }

  function prepareVideoAttachment(videoConfig) {
    chapterPlayer?.destroy();
    chapterPlayer = null;
    videoDecryptGeneration += 1;
    const gen = videoDecryptGeneration;
    currentVideo = videoConfig?.resolve || videoConfig?.chapters?.length || videoConfig?.vaultFile || videoConfig?.src
      ? videoConfig : null;

    if (!letterVideoWrap || !letterVideo) return;
    letterVideo.pause();
    letterVideo.removeAttribute('src');
    letterVideo.removeAttribute('poster');
    revokeActiveVideoUrl();
    letterVideoWrap.classList.remove('is-visible');
    letterVideoWrap.hidden = true;
    letterVideoStatus.hidden = true;
    letterVideoStatus.textContent = '';
    letterVideoFrame.hidden = true;

    if (!currentVideo) return;
    if (currentVideo.resolve) {
      letterVideoCaption.textContent = '2026 Summary';
      const load = async () => {
        attachmentRequest = new AbortController();
        const controller = attachmentRequest;
        const timeout = setTimeout(() => controller.abort(), 15000);
        letterVideoStatus.hidden = false;
        letterVideoStatus.textContent = '正在加载访谈目录…';
        try {
          const video = await videoConfig.resolve(controller.signal);
          if (gen !== videoDecryptGeneration) return;
          const visible = !letterVideoWrap.hidden;
          prepareVideoAttachment(video);
          if (visible) revealVideoAttachment();
        } catch {
          if (gen !== videoDecryptGeneration) return;
          const retry = document.createElement('button');
          retry.className = 'letter-action';
          retry.type = 'button';
          retry.textContent = '重新加载访谈';
          retry.addEventListener('click', load, { once: true });
          letterVideoStatus.replaceChildren(retry);
        } finally {
          clearTimeout(timeout);
          if (attachmentRequest === controller) attachmentRequest = null;
        }
      };
      load();
      return;
    }
    letterVideoCaption.textContent = currentVideo.chapters?.length
      ? '2026 Summary'
      : (currentVideo.caption || '');

    if (currentVideo.chapters?.length) {
      letterVideoFrame.hidden = false;
      chapterPlayer = window.mountChristmasChapters(
        letterVideoFrame, letterVideo, currentVideo.chapters, loadVideoClip,
        window.createChristmasStreams?.(b64ToBytes, decryptBlob)
      );
      return;
    }

    if (currentVideo.src) {
      letterVideo.src = currentVideo.src;
      if (currentVideo.poster) letterVideo.poster = currentVideo.poster;
      letterVideoFrame.hidden = false;
      letterVideo.load();
      return;
    }

    if (currentVideo.vaultFile && currentVideo.keyB64) {
      letterVideoStatus.textContent = 'Preparing your attached video…';
      letterVideoStatus.hidden = false;
      (async () => {
        try {
          const blob = await loadVideoClip(currentVideo);
          if (gen !== videoDecryptGeneration) return;
          activeVideoObjectUrl = URL.createObjectURL(blob);
          letterVideo.src = activeVideoObjectUrl;
          letterVideoStatus.hidden = true;
          letterVideoStatus.textContent = '';
          letterVideoFrame.hidden = false;
          letterVideo.load();
        } catch {
          if (gen !== videoDecryptGeneration) return;
          letterVideoStatus.textContent = 'Unable to load the attached video right now.';
          letterVideoStatus.hidden = false;
        }
      })();
    }
  }

  function revealVideoAttachment() {
    if (!currentVideo || !letterVideoWrap) return;
    letterVideoWrap.hidden = false;
    requestAnimationFrame(() => {
      letterVideoWrap.classList.add('is-visible');
    });
  }

  function resetVideoAttachment() {
    attachmentRequest?.abort();
    attachmentRequest = null;
    chapterPlayer?.destroy();
    chapterPlayer = null;
    currentVideo = null;
    videoDecryptGeneration += 1;
    if (letterVideo) {
      letterVideo.pause();
      try { letterVideo.currentTime = 0; } catch {}
      letterVideo.removeAttribute('src');
    }
    revokeActiveVideoUrl();
    if (bgmPausedForVideo) {
      bgmPausedForVideo = false;
      if (!userPausedBgm) startBgm();
    }
  }

  if (letterVideo) {
    letterVideo.addEventListener('play', () => {
      if (bgm && !bgm.paused) {
        bgmPausedForVideo = true;
        pauseBgm();
      }
    });
    const resumeBgmAfterVideo = () => {
      if (!letterVideo.paused || chapterPlayer?.continuing) return;
      if (bgmPausedForVideo) {
        bgmPausedForVideo = false;
        if (!userPausedBgm) startBgm();
      }
    };
    letterVideo.addEventListener('pause', resumeBgmAfterVideo);
    letterVideo.addEventListener('ended', resumeBgmAfterVideo);
  }

  const markUserScroll = () => {
    if (isWriting) userScrolledLetter = true;
    updateScrollHint();
  };
  function updateScrollHint() {
    if (!scrollHint) return;
    if (letterWrap.hidden || isWriting) {
      scrollHint.hidden = true;
      return;
    }
    const remaining = letter.scrollHeight - letter.clientHeight - letter.scrollTop;
    const atChapters = chapterPlayer && !letterVideoWrap.hidden &&
      letterVideoWrap.getBoundingClientRect().top < letter.getBoundingClientRect().bottom - 60;
    scrollHint.hidden = remaining < 36 || atChapters;
  }
  letter.addEventListener('wheel', markUserScroll, { passive: true });
  letter.addEventListener('touchstart', markUserScroll, { passive: true });
  letter.addEventListener('scroll', updateScrollHint, { passive: true });

  function finishWritingImmediately() {
    stopWriting();
    for (const item of writeChars) {
      item.el.classList.add('is-written');
    }
    writeIndex = writeChars.length;
    quill.classList.remove('is-writing', 'is-lifting');
    skipBtn.hidden = true;
    replayBtn.hidden = false;
    revealFootnote();
    revealVideoAttachment();
    requestAnimationFrame(updateScrollHint);
  }

  function moveQuillToChar(el, stepIndex) {
    const letterRect = letter.getBoundingClientRect();
    const charRect = el.getBoundingClientRect();
    if (!charRect.width && !charRect.height) return null;
    const x = charRect.right - letterRect.left + letter.scrollLeft;
    const y = charRect.bottom - letterRect.top + letter.scrollTop - 3;
    const strokeY = Math.sin(stepIndex * 1.45) * 2.2;
    const tilt = Math.cos(stepIndex * 1.15) * 4.5;
    quill.style.transform = `translate3d(${x.toFixed(1)}px, ${(y + strokeY).toFixed(1)}px, 0) rotate(${tilt.toFixed(1)}deg)`;

    if (!userScrolledLetter) {
      const visibleBottom = letter.scrollTop + letter.clientHeight - 56;
      if (y > visibleBottom) {
        letter.scrollTop = y - letter.clientHeight + 88;
      }
    }
    return { x, y };
  }

  function isCjk(ch) {
    const codePoint = ch.codePointAt(0) || 0;
    return (
      (codePoint >= 0x4e00 && codePoint <= 0x9fff) ||
      (codePoint >= 0x3400 && codePoint <= 0x4dbf) ||
      (codePoint >= 0x3000 && codePoint <= 0x303f) ||
      (codePoint >= 0xff00 && codePoint <= 0xffef)
    );
  }

  function charDelay(item, speedScale) {
    if (item.pauseAfter) return Math.max(45, item.pauseAfter / speedScale);
    const ch = item.ch;
    if (ch === ' ') return Math.max(4, 13 / speedScale);
    if (',;，、；：'.includes(ch)) return Math.max(30, 120 / speedScale);
    if ('.!?。！？…'.includes(ch)) return Math.max(45, 185 / speedScale);
    return Math.max(5, (isCjk(ch) ? 46 : 22) / speedScale);
  }

  function startQuillWriting(initialDelay = 140) {
    replyPaper.hidden = true;
    stopWriting();
    for (const item of writeChars) {
      item.el.classList.remove('is-written');
    }
    writeIndex = 0;

    if (motion.matches || !writeChars.length) {
      finishWritingImmediately();
      return;
    }

    // Adapt writing speed for long letters so even 3000+ chars finish in ~16-20s
    const speedScale = Math.min(5.2, Math.max(1, writeChars.length / 520));
    const maxStepsPerFrame = speedScale > 2.5 ? 6 : 3;

    isWriting = true;
    userScrolledLetter = false;
    skipBtn.hidden = false;
    replayBtn.hidden = true;
    if (scrollHint) scrollHint.hidden = true;
    if (letterFootnote) {
      letterFootnote.classList.remove('is-visible');
      letterFootnote.hidden = true;
    }
    if (letterVideoWrap) {
      letterVideoWrap.classList.remove('is-visible');
      letterVideoWrap.hidden = true;
    }
    quill.classList.remove('is-writing', 'is-lifting');
    letter.scrollTop = 0;

    let lastPos = null;
    let quillShown = false;
    let nextTime = performance.now() + initialDelay;

    function step(now) {
      if (!isWriting) return;
      if (!quillShown && now >= nextTime - 120) {
        lastPos = moveQuillToChar(writeChars[0].el, 0);
        quill.classList.add('is-writing');
        quillShown = true;
      }

      let stepsThisFrame = 0;
      while (writeIndex < writeChars.length && now >= nextTime && stepsThisFrame < maxStepsPerFrame) {
        const current = writeChars[writeIndex];
        current.el.classList.add('is-written');
        const pos = moveQuillToChar(current.el, writeIndex);
        if (pos) lastPos = pos;
        nextTime += charDelay(current, speedScale);
        writeIndex += 1;
        stepsThisFrame += 1;
      }

      if (writeIndex >= writeChars.length) {
        isWriting = false;
        writeRaf = 0;
        skipBtn.hidden = true;
        replayBtn.hidden = false;
        revealFootnote();
        revealVideoAttachment();
        requestAnimationFrame(updateScrollHint);
        if (lastPos) {
          quill.classList.add('is-lifting');
          quill.style.transform = `translate3d(${(lastPos.x + 18).toFixed(1)}px, ${(lastPos.y - 20).toFixed(1)}px, 0) rotate(14deg)`;
        }
        return;
      }

      writeRaf = requestAnimationFrame(step);
    }

    writeRaf = requestAnimationFrame(step);
  }

  function revealLetter() {
    clearOpenTimers();
    sealed.hidden = true;
    letterWrap.hidden = false;
    greeting.focus({ preventScroll: true });
    startQuillWriting(560);
  }

  function openSealedEnvelope() {
    clearOpenTimers();
    stopWriting();
    resetVideoAttachment();
    pick('envelope-recipient').textContent = 'For You';
    sealed.hidden = false;
    letterWrap.hidden = true;
    mail.showModal();
    pick('waiting-letter').hidden = true;
    if (postboxHotspot) postboxHotspot.hidden = true;
    deliver();
  }

  function unsealAndShowLetter(letterData) {
    status.textContent = '';
    code.value = '';
    if (pickupDialog && pickupDialog.open) {
      pickupDialog.close();
    }
    pick('envelope-recipient').textContent = letterData.envelopeRecipient || 'For You';
    resetReply(trialMode ? '' : letterData.replyTicket);
    writeChars = prepareLetterContent(letterData);
    prepareVideoAttachment(letterData.video);

    if (motion.matches) {
      revealLetter();
      return;
    }
    isOpening = true;
    sealed.classList.add('is-opening');
    envelope.classList.add('is-opening');

    openTimers.push(setTimeout(() => {
      sealed.classList.add('is-exiting');
    }, 680));

    openTimers.push(setTimeout(() => {
      revealLetter();
    }, 960));
  }

  if (postboxHotspot) {
    postboxHotspot.addEventListener('click', () => {
      if (!userPausedBgm && bgm && bgm.paused) startBgm();
      openSealedEnvelope();
    });
  }

  if (pickupDialog) {
    pickupDialog.addEventListener('close', () => {
      attempt += 1;
      code.value = '';
      pickupFields.disabled = false;
    });
    pickupDialog.addEventListener('click', (event) => {
      if (event.target === pickupDialog) {
        pickupDialog.close();
      }
    });
  }

  pickupForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (pickupFields.disabled || !pickupDialog.open) return;
    if (!window.crypto?.subtle) {
      status.textContent = '请在手机浏览器中用 HTTPS 打开邀请链接。';
      return;
    }
    const id = ++attempt;
    pickupFields.disabled = true;
    status.textContent = '正在打开…';
    try {
      // A trial must never fall through to an actual letter, even on a wrong password.
      let unlocked;
      if (trialMode) {
        const token = ChristmasTrial.tokenFor(new URL(location.href));
        if (!token) {
          status.textContent = '试寄链接不完整，请重新识别原图中的二维码。';
          return;
        }
        unlocked = await ChristmasTrial.read(token, code.value);
      } else {
        unlocked = await unlockVaultLetter(code.value, true);
      }
      if (id !== attempt || !pickupDialog.open || !mail.open) return;
      if (!unlocked) {
        code.setAttribute('aria-invalid', 'true');
        status.textContent = '密码不对，请再试一次。';
        return;
      }
      unsealAndShowLetter(unlocked);
    } catch {
      if (id === attempt) status.textContent = '暂时无法取信，请检查网络后再试。';
    } finally {
      if (id === attempt) {
        pickupFields.disabled = false;
        if (pickupDialog.open) code.focus({ preventScroll: true });
      }
    }
  });

  function clearPickupStatus() {
    status.textContent = '';
    code.removeAttribute('aria-invalid');
  }

  code.addEventListener('input', clearPickupStatus);

  function requestKey() {
    if (isOpening || pickupDialog.open) return;
    delivery?.cancel();
    clearPickupStatus();
    if (!trialMode) loadVaultIndex().catch(() => {}); // Open retries on failure.
    code.value = '';
    pickupDialog.showModal();
    code.focus({ preventScroll: true });
  }

  envelope.addEventListener('click', requestKey);

  skipBtn.addEventListener('click', () => {
    finishWritingImmediately();
  });

  replayBtn.addEventListener('click', () => {
    letterVideo?.pause();
    startQuillWriting(140);
  });

  const letterFonts = [
    { id: 'cursive', label: 'Aa · Cursive ↻' },
    { id: 'handwriting', label: 'Aa · Handwriting ↻' },
    { id: 'serif', label: 'Aa · Times Italic ↻' },
  ];
  let currentFontIndex = 0;

  if (fontCycleBtn) {
    fontCycleBtn.addEventListener('click', () => {
      currentFontIndex = (currentFontIndex + 1) % letterFonts.length;
      const mode = letterFonts[currentFontIndex];
      letter.dataset.font = mode.id;
      fontCycleBtn.textContent = mode.label;
      requestAnimationFrame(updateScrollHint);
    });
  }

  mail.addEventListener('close', () => {
    resetReply();
    delivery?.cancel();
    delivery = undefined;
    if (pickupDialog.open) pickupDialog.close();
    attempt += 1;
    code.value = '';
    clearOpenTimers();
    stopWriting();
    resetVideoAttachment();
    quill.classList.remove('is-writing', 'is-lifting');
    writeChars = [];
    for (const el of [greeting, letterBody, letterSignature, letterDate, letterFootnote, letterVideoCaption,
                     pick('envelope-recipient')]) el.replaceChildren();
    pick('waiting-letter').hidden = false;
    if (postboxHotspot) postboxHotspot.hidden = false;
  });

  artwork.addEventListener('load', placeSceneDetails);
  if (artwork.complete) placeSceneDetails();
  pickupFields.disabled = false;

  const canvas = pick('snow');
  const context = canvas.getContext('2d');
  let flakes = [];
  let width = 0;
  let height = 0;
  let frame = 0;
  let last = 0;

  function flake(initial) {
    const depth = Math.random();
    return {
      x: Math.random() * width,
      y: initial ? Math.random() * height : -8,
      radius: .55 + depth ** 3 * 2.9,
      speed: 15 + depth ** 2 * 51,
      alpha: .24 + depth * .44,
      depth,
      phase: Math.random() * Math.PI * 2,
    };
  }

  function snow(time, animate) {
    const elapsed = last ? Math.min((time - last) / 1000, .035) : 0;
    last = time;
    context.clearRect(0, 0, width, height);
    for (const item of flakes) {
      if (animate) {
        item.y += item.speed * elapsed;
        item.x += (9 + 18 * item.depth + Math.sin(time / 1130 + item.phase) * 12) * elapsed;
        if (item.y > height + 8) Object.assign(item, flake(false));
        if (item.x > width + 8) item.x = -8;
        if (item.x < -8) item.x = width + 8;
      }
      context.fillStyle = 'rgba(231, 242, 255, ' + item.alpha + ')';
      context.beginPath();
      context.arc(item.x, item.y, item.radius, 0, Math.PI * 2);
      context.fill();
    }
    frame = animate ? requestAnimationFrame(tick) : 0;
  }

  function tick(time) { snow(time, true); }

  function syncSnow() {
    if (!context) return;
    cancelAnimationFrame(frame);
    last = 0;
    const still = motion.matches;
    pick('lantern').style.animationPlayState = still ? 'paused' : 'running';
    snow(performance.now(), !still && !document.hidden);
  }

  function layout() {
    placeSceneDetails();
    if (!context) return;
    width = scene.clientWidth;
    height = scene.clientHeight;
    const density = Math.min(devicePixelRatio || 1, 1.5);
    canvas.width = Math.ceil(width * density);
    canvas.height = Math.ceil(height * density);
    context.setTransform(density, 0, 0, density, 0, 0);
    flakes = Array.from({ length: Math.min(155, Math.max(44, Math.round(width * height / 9200))) }, () => flake(true));
    syncSnow();
  }

  if (motion.addEventListener) motion.addEventListener('change', syncSnow);
  else motion.addListener(syncSnow);
  document.addEventListener('visibilitychange', syncSnow);
  if (window.ResizeObserver) new ResizeObserver(layout).observe(scene);
  else window.addEventListener('resize', layout);
  layout();

  // The invitation contains no credential. Start at the same seal as the postbox.
  if (typeof mail.showModal !== 'function' || !window.crypto?.subtle) {
    const note = document.createElement('p');
    note.lang = 'zh-CN';
    note.className = 'subtitle';
    note.textContent = '当前环境不支持解密，请用手机系统浏览器打开 HTTPS 邀请链接。';
    document.querySelector('.hero').append(note);
    postboxHotspot.disabled = true;
  } else if (trialMode || location.hash === '#open') {
    openSealedEnvelope();
    requestKey();
  }
})();
