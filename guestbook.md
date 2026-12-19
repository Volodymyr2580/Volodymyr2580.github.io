---
layout: lab
title: Guestbook
permalink: /guestbook/index.html
lab_nav: Guestbook
bilingual: true
guestbook: true
comments: false
---
<div id="guestbook">
  <noscript>请启用 JavaScript 查看和提交留言。 Please enable JavaScript to use the guestbook.</noscript>
  <div id="visitors">
    <header class="gb-sky">
      <h1 data-i18n="Guestbook">Guestbook</h1>
      <p data-zh="聊聊你读到的文章、正在做的研究，或是简单打个招呼。">Tell me what you’ve been reading or working on, or just say hello.</p>
    </header>
    <div class="gb-columns">
      <section class="gb-paper">
        <h2 data-zh="写下留言">Leave a note</h2>
        <form id="note-form">
          <label for="nickname"><span data-zh="昵称">Name</span> <small data-zh="（选填）">(optional)</small></label>
          <input id="nickname" maxlength="32" autocomplete="nickname" placeholder="Anonymous" data-hint="匿名访客">
          <input id="website" type="hidden" hidden tabindex="-1" autocomplete="off" aria-hidden="true">
          <label for="note"><span data-zh="留言">Message</span><small id="counter">0 / 600</small></label>
          <textarea id="note" rows="5" maxlength="600" required placeholder="Write a few words…" data-hint="想说点什么？" aria-describedby="privacy counter"></textarea>
          <small id="privacy" data-zh="请勿填写联系方式或其他个人隐私。">Please leave out contact details and other private information.</small>
          <label class="gb-consent"><input id="consent" type="checkbox" required><span data-zh="我同意站主审核后公开我的昵称和留言。">I agree to share my name and message publicly after review.</span></label>
          <button id="send" class="gb-primary" disabled><svg aria-hidden="true" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"><path d="M3 10 21 3l-6 18-4-8zM11 13 21 3"/></svg><span data-zh="提交留言">Send for review</span></button>
          <p id="receipt" role="status"></p>
        </form>
      </section>
      <section class="gb-wall">
        <h2 data-zh="访客留言">Visitor notes</h2>
        <div id="messages"></div>
        <div id="empty" hidden>
          <svg aria-hidden="true" width="128" height="92" viewBox="0 0 128 92" fill="none" stroke-linejoin="round" stroke-linecap="round">
            <ellipse cx="63" cy="82" rx="49" ry="4" fill="#e8f2fa"/>
            <g transform="rotate(-8 64 52)" stroke="#4274a1" stroke-width="1.6">
              <path d="M26 38 62 12Q64 10 67 12L102 38V77H26Z" fill="#a7cbe8"/>
              <path d="M35 57V22H93V57" fill="white"/>
              <path d="M46 33H70M46 40H81M46 47H66" stroke="#9ebcd3"/>
              <path d="M26 38 64 62 102 38V77H26Z" fill="#daedff"/>
              <path d="M26 77 59 53Q64 49 69 53L102 77Z" fill="#eef8ff"/>
            </g>
            <path d="m104 10 2 7 7 2-7 2-2 7-2-7-7-2 7-2zM16 31l1 4 4 1-4 1-1 4-1-4-4-1 4-1z" fill="#eda657"/>
          </svg>
          <strong data-zh="还没有公开的留言">No published notes yet</strong>
          <p data-zh="欢迎写下第一条，审核通过后会出现在这里。">Leave the first note. It will appear here after review.</p>
        </div>
        <p id="read-status" role="status"></p>
        <button id="more" type="button" hidden></button>
      </section>
    </div>
    <div class="gb-access"><a id="manage-link" href="#manage" data-zh="站主管理" hidden>Manage guestbook</a></div>
  </div>
  <section id="owner" hidden>
    <a href="#" data-zh="← 返回留言板">← Back to guestbook</a>
    <h1 data-zh="留言管理">Manage guestbook</h1>
    <form id="login" autocomplete="off">
      <label for="password" data-zh="管理口令">Admin passphrase</label>
      <input id="password" type="password" autocomplete="off" required>
      <button class="gb-primary" data-zh="进入管理页">Sign in</button>
    </form>
    <p id="admin-status" role="status"></p>
    <div id="inbox" hidden>
      <div class="gb-actions">
        <button data-filter="pending"><span data-zh="待审核">Pending</span> <span></span></button>
        <button data-filter="published"><span data-zh="已公开">Published</span> <span></span></button>
        <button data-filter="hidden"><span data-zh="已隐藏">Hidden</span> <span></span></button>
        <button data-filter="christmas"><span data-zh="圣诞回信">Christmas replies</span> <span></span></button>
        <button id="refresh" data-zh="刷新">Refresh</button>
        <button id="logout" data-zh="退出">Sign out</button>
      </div>
      <div id="queue"></div>
      <button id="older" data-zh="加载更多" hidden>Load more</button>
    </div>
  </section>
</div>
