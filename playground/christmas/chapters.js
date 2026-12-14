// Shared by the offline interview and the attachment at the end of a letter.
window.mountChristmasChapters = function (frame, video, chapters, getClip) {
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
    select(i, true);
    // The letter has its own scroll area, separate from the directory.
    video.scrollIntoView({ block: 'nearest', behavior: 'instant' });
  }

  function cancelUpcoming() {
    upcoming?.request.abort();
    upcoming = null;
  }

  // Only fetch one clip ahead, near the end of a playing chapter.
  function queueNext() {
    if (!canAdvance() || loading || upcoming || video.paused ||
        !Number.isFinite(video.duration) || video.duration - video.currentTime > 15) return;
    const controller = new AbortController();
    const pending = Promise.resolve(getClip(chapters[active + 1], controller.signal, report(controller))).catch(() => null);
    upcoming = { index: active + 1, request: controller, pending };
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

  async function select(i, play) {
    if (!chapters[i]) return;
    const rate = video.playbackRate;
    loading = true;
    const cached = upcoming?.index === i ? upcoming : null;
    if (cached) upcoming = null;
    release();
    request = cached?.request || new AbortController();
    const { signal } = request;
    active = i;
    const item = chapters[i];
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
    message('正在准备视频…');
    try {
      let source = cached && await cached.pending;
      if (signal.aborted) return;
      if (!source) source = await getClip(item, signal, report(request));
      if (signal.aborted) return;
      if (source instanceof Blob) objectUrl = URL.createObjectURL(source);
      loading = false;
      message('');
      if (i > 0) video.removeAttribute('poster');
      video.src = objectUrl || source;
      video.load();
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
    if (!loading) {
      message('');
      setCaptions();
    }
  }, events);
  video.addEventListener('loadeddata', () => {
    if (!loading) setCaptions();
  }, events);
  video.addEventListener('play', () => {
    if (!loading) positionText();
  }, events);
  video.addEventListener('playing', () => {
    message('');
    positionText();
  }, events);
  video.addEventListener('error', () => {
    if (video.error && !loading) message('视频加载失败，请重新选择该题。');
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
  select(0, false);

  return {
    get continuing() {
      return loading || (video.ended && canAdvance());
    },
    destroy() {
      lifetime.abort();
      resize?.disconnect();
      trackElement.remove();
      release();
      frame.replaceChildren(video);
    },
  };
};
