(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const form = byId('editor');
  const name = byId('name');
  const phrase = byId('phrase');
  const image = byId('image');
  const paper = new Image();
  paper.src = image.src;
  const pending = byId('pending');
  const actions = document.querySelector('.actions');
  const error = byId('error');
  const field = byId('url');
  const output = document.querySelector('output');
  let objectUrl, revision = 0, timer;

  function showPending(text) {
    pending.textContent = text;
    pending.hidden = false;
    actions.hidden = true;
    field.hidden = true;
    field.value = '';
    image.src = paper.src;
    image.alt = '圣诞树信纸';
    byId('save').removeAttribute('href');
    byId('open').removeAttribute('href');
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
  function changed() {
    revision++;
    byId('make').disabled = false;
    error.textContent = '';
    showPending('生成后，这里会换上新的称呼和二维码。');
  }
  form.addEventListener('input', changed);
  async function generate(initial) {
    const job = ++revision;
    const recipient = name.value.trim();
    const code = phrase.value;
    error.textContent = '';
    if (!recipient || !ChristmasTrial.normalize(code)) {
      error.textContent = '请填写称呼和口令。口令不能只有空格或短横线。';
      return;
    }
    byId('make').disabled = true;
    showPending('正在制作邀请函…');
    try {
      const url = new URL('../invite/', location.href);
      if (recipient === name.defaultValue && code === phrase.defaultValue) {
        url.searchParams.set('trial', 'snow');
      } else {
        url.searchParams.set('trial', 'card');
        url.hash = await ChristmasTrial.seal(recipient, code);
      }
      await paper.decode();
      if (job !== revision) return;
      const canvas = document.createElement('canvas');
      canvas.width = 1080;
      canvas.height = 1840;
      paintChristmasCard(canvas.getContext('2d'), paper, recipient, url.href);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
      if (!blob) throw Error('Image not ready');
      if (job !== revision) return;
      objectUrl = URL.createObjectURL(blob);
      image.src = objectUrl;
      image.alt = '给' + recipient + '的圣诞邀请函';
      byId('save').href = objectUrl;
      byId('save').download = '圣诞邀请函-' + recipient.replace(/[\\/:*?"<>|]/g, '') + '.png';
      byId('open').href = url.href;
      field.value = url.href;
      pending.hidden = true;
      actions.hidden = false;
      if (!initial) {
        byId('result').focus({preventScroll:true});
        byId('result').scrollIntoView({block:'center'});
      }
    } catch {
      if (job !== revision) return;
      error.textContent = '制作失败，请在手机系统浏览器中打开这个 HTTPS 页面重试。';
      pending.textContent = '等待重新生成';
    } finally {
      if (job === revision) byId('make').disabled = false;
    }
  }
  form.addEventListener('submit', event => {
    event.preventDefault();
    generate(false);
  });
  async function copy(target) {
    if (!target.value) return;
    clearTimeout(timer);
    const isUrl = target === field;
    try {
      await navigator.clipboard.writeText(target.value);
      output.textContent = isUrl ? '已复制链接，不含口令' : '已复制口令';
    } catch {
      target.hidden = false;
      target.focus();
      target.select();
      output.textContent = '已选中，请长按复制';
    }
    timer = setTimeout(() => { output.textContent = ''; }, 2300);
  }
  if ('CommandEvent' in window) {
    document.addEventListener('command', event => {
      if (event.command === '--copy') copy(event.target);
    }, true);
  } else {
    document.addEventListener('click', event => {
      const button = event.target.closest('button[command="--copy"]');
      if (button) copy(byId(button.getAttribute('commandfor')));
    });
  }
  generate(true);
})();
