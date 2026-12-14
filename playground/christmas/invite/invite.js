(() => {
  'use strict';
  // Preserve the isolated trial even if the tree animation is unavailable.
  const trial = new URLSearchParams(location.search).get('trial');
  if (trial !== null) {
    const target = new URL('../', location.href);
    target.searchParams.set('trial', trial === 'snow' ? 'snow' : 'card');
    if (trial === 'card') target.hash = location.hash;
    document.querySelector('.open').href = target.href;
  }
  const canvas = document.getElementById('winter');
  if (!canvas.getContext('2d', { alpha: false }) || typeof makeWinterScene !== 'function') return;
  const control = document.getElementById('motion');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const portrait = matchMedia('(max-aspect-ratio: 1/1)');
  const makeCanvas = (width, height) => {
    const c = document.createElement('canvas');
    c.width = width;
    c.height = height;
    return c;
  };
  let draw, frame, last, bounds;
  let paused = reduce.matches, skipped = false;
  let time = paused ? 2 : 0, turn = 0, wave = -2;
  let pointer, lastX, travel;
  let slow = false;
  function paint() {
    const enter = 1 - Math.pow(1 - Math.min(time / 1.65, 1), 3);
    draw(time, .61 - time * .16 + turn, enter, (time - wave) * 1.15);
  }
  function tick(stamp) {
    if (paused || skipped || document.hidden) return;
    frame = requestAnimationFrame(tick);
    if (!last) last = stamp;
    const elapsed = stamp - last;
    if (elapsed < (slow ? 45 : 31)) return;
    time += Math.min(elapsed / 1000, .08);
    last = stamp;
    const start = performance.now();
    paint();
    if (performance.now() - start > 46 && !slow && time > .6) {
      slow = true;
      resize(true);
    }
  }
  function schedule() {
    cancelAnimationFrame(frame);
    last = 0;
    if (!paused && !skipped && !document.hidden) frame = requestAnimationFrame(tick);
    control.hidden = false;
    control.classList.toggle('paused', paused);
    control.setAttribute('aria-label', paused ? '播放动画' : '暂停动画');
  }
  function resize(force = false) {
    const width = canvas.clientWidth, h = canvas.clientHeight;
    const mobile = portrait.matches;
    const a = document.querySelector('header').getBoundingClientRect();
    const b = document.querySelector('.delivery').getBoundingClientRect();
    const gap = mobile ? b.top - a.bottom : h;
    const key = [width, h, gap, mobile].join('/');
    if ((key === bounds && !force) || !width || !h) return;
    bounds = key;
    const density = Math.min(window.devicePixelRatio || 1, slow ? 1.25 : 2, Math.sqrt(2800000 / (width*h)));
    canvas.width = Math.round(width * density);
    canvas.height = Math.round(h * density);
    const height = mobile ? Math.min(gap * .82, width * 1.12) : Math.min(h * .765, width * .59);
    const top = mobile ? a.bottom - canvas.getBoundingClientRect().top + (gap - height) * .63 : h * .522 - height / 2;
    draw = makeWinterScene(canvas, makeCanvas, {
      x: canvas.width * (mobile ? .5 : .72), top: top * density, height: height * density,
      density, light: slow || (navigator.hardwareConcurrency || 6) < 5
    });
    paint();
  }
  control.addEventListener('click', () => {
    paused = !paused;
    time = Math.max(time, 1.65);
    paint();
    schedule();
  });
  canvas.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button) return;
    pointer = event.pointerId;
    canvas.setPointerCapture(pointer);
    lastX = event.clientX;
    travel = 0;
  });
  canvas.addEventListener('pointermove', event => {
    if (pointer !== event.pointerId) return;
    const dx = event.clientX - lastX;
    lastX = event.clientX;
    travel += Math.abs(dx);
    turn -= dx * .011;
    if (paused) paint();
  });
  canvas.addEventListener('pointerup', event => {
    if (pointer === event.pointerId && travel < 8 && !paused) wave = time;
    pointer = null;
  });
  canvas.addEventListener('pointercancel', () => { pointer = null; });
  document.addEventListener('visibilitychange', schedule);
  window.addEventListener('pagehide', () => cancelAnimationFrame(frame));
  window.addEventListener('pageshow', schedule);
  canvas.addEventListener('contentvisibilityautostatechange', e => { skipped = e.skipped; schedule(); });
  const changeMotion = () => {
    paused = reduce.matches;
    time = Math.max(time, 1.65);
    paint();
    schedule();
  };
  if (reduce.addEventListener) reduce.addEventListener('change', changeMotion);
  else reduce.addListener(changeMotion);
  if (window.ResizeObserver) {
    const observer = new ResizeObserver(() => resize());
    for (const el of [canvas, document.querySelector('header'), document.querySelector('.delivery')]) observer.observe(el);
  } else window.addEventListener('resize', () => resize());
  resize();
  schedule();
})();
