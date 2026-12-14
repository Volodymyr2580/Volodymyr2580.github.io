// Shared by the offline interview and the attachment at the end of a letter.
window.mountChristmasChapters = function (frame, video, chapters, getClip, streams) {
  'use strict';
  const player = document.createElement('section');
  player.className = 'interview';
  player.lang = 'zh-CN';
  player.setAttribute('aria-label', '访谈播放器');
  player.innerHTML = `
    <div class="iv-layout">
      <div class="iv-main">
        <div class="iv-screen"><p class="iv-status" role="status" hidden></p></div>
        <div class="iv-subs" hidden><div></div><div lang="en"></div></div>
        <div class="iv-bar">
          <div class="iv-step">
            <button type="button" data-prev aria-label="上一段">‹</button>
            <span class="iv-count"></span>
            <button type="button" data-next aria-label="下一段">›</button>
          </div>
          <label><input type="checkbox" checked> 自动连播</label>
          <select aria-label="字幕">
            <option value="both">中英双语</option>
            <option value="zh">中文</option>
            <option value="en">English</option>
            <option value="off">关闭字幕</option>
          </select>
        </div>
        <div class="iv-question" aria-live="polite">
          <p></p><p lang="en"></p>
        </div>
      </div>
      <nav aria-label="访谈目录">
        <div class="iv-heading">访谈目录 <span></span></div>
        <div class="iv-list"></div>
      </nav>
    </div>`;
  const find = selector => player.querySelector(selector);
  const list = find('.iv-list');
  const prev = find('[data-prev]');
  const next = find('[data-next]');
  const auto = find('input');
  const language = find('select');
  const status = find('.iv-status');
  const subs = find('.iv-subs');
  const lifetime = new AbortController();
  const events = { signal: lifetime.signal };
  let active = 0;
  let request;
  let objectUrl;
  let loading = false;
  let upcoming;
  let nearby;
  let streaming = false;
  let started = false;
  const trackElement = document.createElement('track');
  trackElement.kind = 'subtitles';
  trackElement.label = '访谈字幕';
  trackElement.srclang = 'zh';
  trackElement.default = true;
  video.append(trackElement);
  const track = trackElement.track;
  track?.addEventListener('cuechange', renderText, events);
  if (video.textTracks && typeof video.textTracks.addEventListener === 'function') {
    video.textTracks.addEventListener('addtrack', disableEmbeddedTracks, events);
  }
  const canAdvance = () => auto.checked && active + 1 < chapters.length;
  frame.append(player);
  find('.iv-screen').append(video);

  function clock(ms) {
    const seconds = Math.round(ms / 1000);
    return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
  }

  find('.iv-heading span').textContent = chapters.length + ' 段 · ' +
    clock(chapters.reduce((sum, c) => sum + c.duration, 0));
  const buttons = chapters.map((c, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.title = c.zh;
    for (const text of [c.id, c.title, clock(c.duration)]) {
      const span = document.createElement('span');
      span.textContent = text;
      button.append(span);
    }
    button.addEventListener('click', () => choose(i));
    list.append(button);
    return button;
  });

  // Use a normal text track for fullscreen, including the system player on iOS.
  // Keep a dedicated subtitle strip below inline videos so bilingual cues render reliably on first load.
  function isFullscreen() {
    return Boolean(
      document.fullscreenElement ||
      video.webkitDisplayingFullscreen ||
      (video.matches && video.matches(':fullscreen'))
    );
  }

  function disableEmbeddedTracks() {
    if (!video.textTracks) return;
    for (const t of video.textTracks) {
      if (t !== track) t.mode = 'disabled';
    }
  }

  function activeCueText() {
    const cues = chapters[active]?.cues;
    if (Array.isArray(cues) && cues.length && Number.isFinite(video.currentTime)) {
      const ms = video.currentTime * 1000;
      for (const [start, end, zh, en] of cues) {
        if (ms >= start && ms <= end) {
          return language.value === 'zh' ? zh : language.value === 'en' ? en : zh + '\n' + en;
        }
      }
      return '';
    }
    return track?.activeCues?.[0]?.text || '';
  }

  function renderText() {
    if (language.value === 'off') {
      subs.firstElementChild.textContent = '';
      subs.lastElementChild.textContent = '';
      return;
    }
    const text = activeCueText();
    const lines = text.split('\n');
    subs.firstElementChild.textContent = lines[0] || '';
    subs.lastElementChild.textContent = lines[1] || '';
  }

  function positionText() {
    const fullscreen = isFullscreen();
    const off = language.value === 'off';
    subs.hidden = fullscreen || off;
    disableEmbeddedTracks();
    if (track) track.mode = off ? 'disabled' : fullscreen ? 'showing' : 'hidden';
    renderText();
  }

  function setCaptions() {
    if (loading || !video.currentSrc) return;
    disableEmbeddedTracks();
    if (!track) return positionText();
    track.mode = 'hidden';
    if (track.cues && window.VTTCue) {
      while (track.cues.length) track.removeCue(track.cues[0]);
      for (const [start, end, zh, en] of chapters[active].cues) {
        const text = language.value === 'zh' ? zh : language.value === 'en' ? en : zh + '\n' + en;
        track.addCue(new VTTCue(start / 1000, end / 1000, text));
      }
    }
    positionText();
  }

  function message(text) {
    status.textContent = text;
    status.hidden = !text;
  }

  function report(controller) {
    return (done, total) => {
      if (controller !== request || controller.signal.aborted || !loading) return;
      const percent = Math.floor(done * 100 / total);
      message(done === total ? '正在解密视频…' :
        `正在下载本段 ${percent}% · 共 ${(total / 1000000).toFixed(1)} MB`);
    };
  }

  function choose(i) {
    nearby?.disconnect();
    select(i, true);
    // The letter has its own scroll area, separate from the directory.
    video.scrollIntoView({ block: 'nearest', behavior: 'instant' });
  }

  function cancelUpcoming() {
    upcoming?.request.abort();
    upcoming = null;
  }

  const canStream = item => streams && item.mimeType === 'video/mp4' && item.vaultFile;

  function warm(i) {
    const controller = new AbortController();
    const item = chapters[i];
    const pending = (canStream(item)
      ? streams.prepare(item, controller.signal, 'low')
      : Promise.resolve(getClip(item, controller.signal, report(controller)))).catch(() => null);
    upcoming = { index: i, request: controller, pending };
  }

  // For automatic playback, only warm the beginning of the next question.
  function queueNext() {
    if (!canAdvance() || loading || upcoming || video.paused ||
        !Number.isFinite(video.duration) || video.duration - video.currentTime > 15) return;
    // Let this chapter finish buffering first.
    const ranges = video.buffered;
    if (streaming && (!ranges.length || ranges.end(ranges.length - 1) < video.duration - .1)) return;
    warm(active + 1);
  }

  function release() {
    cancelUpcoming();
    request?.abort();
    video.pause();
    video.removeAttribute('src');
    video.load();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }

  async function select(i, play, recovery = null) {
    if (!chapters[i]) return;
    started = true;
    const rate = video.playbackRate;
    loading = true;
    const cached = upcoming?.index === i ? upcoming : null;
    if (cached) upcoming = null;
    release();
    request = cached?.request || new AbortController();
    const { signal } = request;
    active = i;
    const item = chapters[i];
    streaming = !recovery && !!canStream(item);
    prev.disabled = i === 0;
    next.disabled = i === chapters.length - 1;
    find('.iv-count').textContent = i ? item.id : item.title;
    find('.iv-question p').textContent = item.zh;
    find('.iv-question [lang=en]').textContent = item.en;
    buttons.forEach((button, j) => button.setAttribute('aria-current', i === j ? 'true' : 'false'));
    const button = buttons[i];
    if (button.offsetTop < list.scrollTop ||
        button.offsetTop + button.offsetHeight > list.scrollTop + list.clientHeight) {
      list.scrollTop = button.offsetTop - list.clientHeight / 2 + button.offsetHeight / 2;
    }
    subs.firstElementChild.textContent = '';
    subs.lastElementChild.textContent = '';
    message(streaming ? '正在缓冲…' : '正在准备视频…');
    if (i > 0) video.removeAttribute('poster');
    if (streaming) {
      const prepared = (async () => {
        const head = await cached?.pending;
        if (head || signal.aborted) return head;
        return streams.prepare(item, signal);
      })().catch(() => null);
      const fallback = bytes => {
        if (!signal.aborted) select(i, !video.paused || (play && loading), { bytes, time: video.currentTime });
      };
      try {
        streams.attach(video, item, signal, prepared, fallback);
        video.playbackRate = rate;
        if (play) {
          video.play().catch(err => {
            if (signal.aborted || err.name === 'AbortError') return;
            if (err.name === 'NotAllowedError') message('点视频上的播放键继续观看。');
            else fallback();
          });
        }
      } catch {
        fallback();
      }
      return;
    }
    try {
      let source = cached && await cached.pending;
      if (signal.aborted) return;
      if (!source) source = await getClip(item, signal, report(request), recovery?.bytes);
      if (signal.aborted) return;
      if (source instanceof Blob) objectUrl = URL.createObjectURL(source);
      loading = false;
      message('');
      video.src = objectUrl || source;
      video.load();
      if (recovery?.time > 0) video.currentTime = recovery.time;
      video.playbackRate = rate;
      if (play) await video.play();
    } catch (err) {
      if (signal.aborted) return;
      loading = false;
      message(err.name === 'NotAllowedError' ? '点视频上的播放键继续观看。' :
        '这段视频暂时无法播放，请重新选择该题重试。');
    }
  }

  prev.addEventListener('click', () => choose(active - 1));
  next.addEventListener('click', () => choose(active + 1));
  language.addEventListener('change', setCaptions);
  auto.addEventListener('change', () => auto.checked ? queueNext() : cancelUpcoming());
  video.addEventListener('timeupdate', () => {
    queueNext();
    renderText();
  }, events);
  video.addEventListener('seeked', renderText, events);
  video.addEventListener('loadedmetadata', () => {
    if (streaming) loading = false;
    if (!loading) {
      message('');
      setCaptions();
    }
  }, events);
  video.addEventListener('loadeddata', () => {
    if (!loading) {
      message('');
      setCaptions();
    }
  }, events);
  video.addEventListener('waiting', () => {
    if (streaming && !video.paused) message('正在缓冲…');
  }, events);
  video.addEventListener('play', () => {
    if (!loading) positionText();
  }, events);
  video.addEventListener('playing', () => {
    message('');
    positionText();
  }, events);
  video.addEventListener('error', () => {
    if (video.error && !loading && !streaming) message('视频加载失败，请重新选择该题。');
  }, events);
  video.addEventListener('ended', () => {
    if (canAdvance()) select(active + 1, true);
  }, events);
  const resize = window.ResizeObserver ? new ResizeObserver(positionText) : null;
  resize?.observe(video);
  document.addEventListener('fullscreenchange', positionText, events);
  video.addEventListener('webkitbeginfullscreen', positionText, events);
  video.addEventListener('webkitendfullscreen', positionText, events);
  positionText();
  // While reading, prepare just the intro's first keyframe group. Reuse the
  // in-flight request at the player; closing or choosing another topic aborts it.
  if (canStream(chapters[0]) && !navigator.connection?.saveData) warm(0);
  // Defer mounting the decoder (or downloading an entire legacy chapter)
  // until the attachment approaches the viewport.
  if (window.IntersectionObserver && getClip) {
    nearby = new IntersectionObserver(entries => {
      if (started || !entries.some(entry => entry.isIntersecting)) return;
      nearby.disconnect();
      select(0, false);
    }, { rootMargin: '320px 0px' });
    nearby.observe(video);
  } else {
    select(0, false);
  }

  return {
    get continuing() {
      return loading || (video.ended && canAdvance());
    },
    destroy() {
      lifetime.abort();
      nearby?.disconnect();
      resize?.disconnect();
      trackElement.remove();
      release();
      frame.replaceChildren(video);
    },
  };
};
