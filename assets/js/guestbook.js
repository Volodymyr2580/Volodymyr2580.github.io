(function () {
  'use strict';

  const home = 'https://volodymyr.cn';
  const api = home + '/api/guestbook/';
  const local = location.origin === home;
  const byId = id => document.getElementById(id);
  const root = byId('guestbook');
  const chinese = () => document.documentElement.lang === 'zh-CN';

  function translate(el) {
    if (el.dataset.en === undefined) el.dataset.en = el.textContent;
    el.textContent = chinese() ? el.dataset.zh : el.dataset.en;
  }

  function language() {
    root.querySelectorAll('[data-zh]').forEach(translate);
    root.querySelectorAll('[data-hint]').forEach(el => {
      if (!el.dataset.defaultHint) el.dataset.defaultHint = el.placeholder;
      el.placeholder = chinese() ? el.dataset.hint : el.dataset.defaultHint;
    });
  }
  language();
  new MutationObserver(language).observe(document.documentElement, {attributeFilter: ['lang']});

  function say(el, en = '', zh = '', error = false) {
    el.dataset.en = en;
    el.dataset.zh = zh;
    el.classList.toggle('gb-error', error);
    translate(el);
  }

  function failure(el, error) {
    if (error.status === 429) say(el, 'Too many requests. Try again in a minute.', '操作频繁，请稍等一分钟再试。', true);
    else if (error.status === 400) say(el, 'Check for blank text or special control characters.', '请检查内容是否为空或含有特殊控制字符。', true);
    else if (error.status === 409) say(el, 'This note changed. Refresh before editing.', '这条留言有更新，请刷新后再编辑。', true);
    else say(el, 'Could not reach the guestbook. Please try again.', '暂时无法连接留言板，请稍后重试。', true);
  }

  async function request(path, data, key) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 15000);
    try {
      const headers = {};
      if (data) headers['Content-Type'] = 'application/json';
      if (key) headers.Authorization = 'Bearer ' + key;
      const response = await fetch(api + path, {
        method: data ? 'POST' : 'GET', headers, body: JSON.stringify(data),
        cache: 'no-store', credentials: 'omit', redirect: 'error',
        referrerPolicy: 'no-referrer', signal: controller.signal
      });
      if (!response.ok) throw Object.assign(new Error('Guestbook request failed'), {status: response.status});
      return await response.json();
    } finally {
      clearTimeout(timer);
    }
  }

  // Visitor text is always a text node, including in the private review queue.
  function append(parent, tag, text) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    parent.appendChild(el);
    return el;
  }

  function render(parent, item, privateView) {
    const article = append(parent, 'article');
    const header = append(article, 'header');
    const name = append(header, 'strong', item.nickname);
    if (!item.nickname) say(name, 'Anonymous', '匿名访客');
    const date = new Date(item.created * 1000).toISOString().slice(0, 10);
    append(header, 'time', date).dateTime = date;
    append(article, 'p', item.body);
    if (privateView && item.status === 'christmas') {
      say(append(article, 'small'), 'Private Christmas reply · Only you can see this', '圣诞回信 · 仅你可见');
    } else if (privateView) {
      controls(article, item);
    } else if (item.reply) {
      const answer = append(article, 'div');
      answer.className = 'gb-answer';
      say(append(answer, 'strong'), 'Wenzhe’s reply', '站主回复');
      append(answer, 'p', item.reply);
    }
  }

  const form = byId('note-form');
  const note = byId('note');
  const send = byId('send');
  const receipt = byId('receipt');
  function count() {
    byId('counter').textContent = note.value.length + ' / 600';
  }
  count();
  form.addEventListener('input', () => { count(); say(receipt); });
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (send.disabled) return;
    if (!note.value.trim()) {
      say(receipt, 'Please write a message.', '请先写下留言。', true);
      note.focus();
      return;
    }
    const data = {
      nickname: byId('nickname').value.trim(), body: note.value.trim(),
      consent: byId('consent').checked, website: byId('website').value
    };
    Array.from(form.elements).forEach(el => { el.disabled = true; });
    say(receipt, 'Sending…', '提交中…');
    try {
      const result = await request('messages', data);
      if (!result.accepted) throw new Error('Unexpected response');
      form.reset();
      count();
      say(receipt, 'Thank you! Your note is waiting for review.', '谢谢你的留言！审核通过后会在这里公开。');
    } catch (error) {
      failure(receipt, error);
    } finally {
      Array.from(form.elements).forEach(el => { el.disabled = false; });
    }
  });
  send.disabled = false;

  const more = byId('more');
  let publicPage = 0;
  async function read(before = 0) {
    const page = ++publicPage;
    const status = byId('read-status');
    const list = byId('messages');
    more.hidden = byId('empty').hidden = true;
    if (!before) list.replaceChildren();
    say(status, 'Loading notes…', '正在加载留言…');
    try {
      const result = await request('messages' + (before ? '?before=' + before : ''));
      if (page !== publicPage) return;
      result.items.forEach(item => render(list, item, false));
      say(status);
      byId('empty').hidden = !!list.childElementCount;
      if (result.next) {
        more.hidden = false;
        say(more, 'Load more', '加载更多');
        more.onclick = () => read(result.next);
      }
    } catch (error) {
      if (page !== publicPage) return;
      failure(status, error);
      more.hidden = false;
      say(more, 'Try again', '重试');
      more.onclick = () => read(before);
    }
  }

  const login = byId('login');
  const password = byId('password');
  const inbox = byId('inbox');
  const queue = byId('queue');
  const info = byId('admin-status');
  const filters = inbox.querySelectorAll('[data-filter]');
  let token = '';
  let session = 0;
  let current = 'pending';
  let next = null;

  function busy(value) {
    root.querySelectorAll('#login button, #inbox button:not(#logout), #inbox textarea').forEach(el => {
      el.disabled = value;
    });
    password.disabled = value;
  }

  function logout() {
    session++;
    token = password.value = '';
    login.hidden = false;
    inbox.hidden = true;
    queue.replaceChildren();
    say(info);
    busy(false);
  }

  async function moderate(action, filter, before = 0) {
    if (!local || !token) return;
    const version = session;
    busy(true);
    say(info, action ? 'Saving…' : 'Loading…', action ? '正在保存…' : '正在加载…');
    let saved = false;
    try {
      if (action) {
        await request('manage', action, token);
        if (version !== session) return;
        saved = true;
        queue.replaceChildren();
      }
      const data = await request('manage', {action: 'list', status: filter, before}, token);
      if (version !== session) return;
      current = filter;
      next = data.next;
      byId('older').hidden = !next;
      login.hidden = true;
      inbox.hidden = false;
      filters.forEach(btn => {
        const category = btn.dataset.filter;
        btn.setAttribute('aria-pressed', String(category === filter));
        btn.lastElementChild.textContent = data.counts[category] || '0';
      });
      if (!before) queue.replaceChildren();
      data.items.forEach(item => render(queue, item, true));
      if (saved) say(info, 'Saved.', '已保存。');
      else if (!queue.childElementCount) say(info, 'No notes here.', '这里暂时没有留言。');
      else say(info);
    } catch (error) {
      if (version !== session) return;
      if (error.status === 401) {
        logout();
        say(info, 'Incorrect passphrase.', '管理口令有误。', true);
      } else if (saved) say(info, 'Saved. Refresh to reload the list.', '已保存，请刷新列表。');
      else failure(info, error);
    } finally {
      if (version === session) busy(false);
    }
  }

  function controls(article, item) {
    const label = append(article, 'label');
    say(label, 'Reply (optional)', '回复（选填）');
    const reply = append(article, 'textarea');
    reply.id = label.htmlFor = 'reply-' + item.id;
    reply.rows = 3;
    reply.maxLength = 800;
    reply.value = item.reply;
    const actions = append(article, 'div');
    actions.className = 'gb-actions';
    function update(status) {
      moderate({action: 'update', id: item.id, revision: item.revision, status, reply: reply.value.trim()}, current);
    }
    const publish = append(actions, 'button');
    publish.className = 'gb-primary';
    if (item.status === 'published') say(publish, 'Save reply', '保存回复');
    else say(publish, 'Publish note and reply', '公开留言及回复');
    publish.onclick = () => update('published');
    if (item.status !== 'hidden') {
      const hide = append(actions, 'button');
      say(hide, 'Hide', '隐藏');
      hide.onclick = () => update('hidden');
    }
  }

  login.addEventListener('submit', event => {
    event.preventDefault();
    if (!local || !password.value.trim()) return;
    token = password.value.trim();
    password.value = '';
    moderate(null, 'pending');
  });
  filters.forEach(btn => { btn.onclick = () => moderate(null, btn.dataset.filter); });
  byId('refresh').onclick = () => moderate(null, current);
  byId('older').onclick = () => moderate(null, current, next);
  byId('logout').onclick = logout;
  byId('manage-link').hidden = !local;

  function route() {
    logout();
    const managing = local && location.hash === '#manage';
    byId('owner').hidden = !managing;
    byId('visitors').hidden = managing;
    if (!managing) read();
    window.scrollTo(0, 0);
  }
  window.addEventListener('hashchange', route);
  window.addEventListener('pagehide', logout);
  route();
}());
