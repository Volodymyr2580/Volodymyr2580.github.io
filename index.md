---
layout: lab
bilingual: true
home_profile: true
title: About Me
description: Wenzhe Sheng, PhD student at the School of Earth and Space Sciences, Peking University. My interests span geophysics, deep learning, planetary science and science communication.
comments: false
lab_nav: About Me
lab_subtitle: personal academic homepage
---

<div class="home-profile">
  <header class="home-intro">
    <img class="home-sky" src="{{ '/assets/images/sky-and-sea.jpg' | relative_url }}" width="2280" height="1280" alt="" fetchpriority="high">
    <img class="home-portrait" src="{{ '/images/' | append: site.owner.avatar | relative_url }}" width="238" height="357" alt="{{ site.owner.name | escape }}">
    <h1 id="home-title">{{ site.owner.name | escape }}</h1>
    <p class="home-summary" data-i18n="home.overview">I am a PhD student in the 2026 cohort at the School of Earth and Space Sciences, Peking University. My interests span geophysics, deep learning, planetary science, and science communication.</p>
    <div class="home-contact" role="group" aria-label="Contact links" data-i18n-aria-label="Contact links">
      {% if site.owner.email %}<a href="mailto:{{ site.owner.email }}" title="{{ site.owner.email | escape }}">{% include home-icon.html name="mail" %}<span data-i18n="Email">Email</span></a>{% endif %}
      {% if site.owner.github %}<a href="https://github.com/{{ site.owner.github }}">{% include home-icon.html name="github" %}GitHub</a>{% endif %}
      {% if site.owner.zhihu %}<a href="{{ site.owner.zhihu }}">{% include home-icon.html name="zhihu" %}<span data-i18n="Zhihu">Zhihu</span></a>{% endif %}
    </div>
  </header>

  <section class="home-research" aria-labelledby="home-research-title">
    <h2 id="home-research-title" data-i18n="Research Interests">Research Interests</h2>
    <ol class="home-interests" role="list">
      <li>{% include home-icon.html name="layers" %}<h3 data-i18n="home.interest.inverse">Geophysical inverse problems × deep learning</h3></li>
      <li>{% include home-icon.html name="signal" %}<h3 data-i18n="home.interest.data">Geophysical data processing × deep learning</h3></li>
      <li>{% include home-icon.html name="planet" %}<h3 data-i18n="home.interest.planetary">Planetary science — currently the Moon and Mars</h3></li>
      <li>{% include home-icon.html name="book" %}<h3 data-i18n="home.interest.outreach">Geoscience communication and outreach</h3></li>
    </ol>
  </section>

  <section class="home-education" aria-labelledby="home-education-title">
    <h2 id="home-education-title" data-i18n="home.education">Education</h2>
    <article class="home-education-entry">
      <time datetime="2026-09" data-i18n="home.phd.period">2026.09–present</time>
      <div>
        <h3 data-i18n="home.phd.title">PhD student, Peking University</h3>
        <p data-i18n="home.phd.school">School of Earth and Space Sciences</p>
      </div>
    </article>
    <article class="home-education-entry">
      <span class="home-period">2022–2026</span>
      <div>
        <h3 data-i18n="home.bachelors.title">Bachelor of Science, Peking University</h3>
        <p data-i18n="取得数学与应用数学专业和物理学（地球物理方向）两个理学学士学位。">Earned two Bachelor of Science degrees: Mathematics and Applied Mathematics, and Physics (Geophysics).</p>
      </div>
    </article>
  </section>

  <section class="home-about-me" aria-labelledby="home-personal-title">
    <h2 id="home-personal-title" data-i18n="home.personal.title">Self Introduction</h2>
    <div class="home-personal">
      <div class="home-story">
        <p class="home-greeting" data-i18n="home.personal.greeting">Hi! I'm Volodymyr.</p>
        <p data-i18n="home.personal.identity">I'm currently a PhD student at the School of Earth and Space Sciences, Peking University.</p>
        <p data-i18n="home.personal.character">I'd describe myself as optimistic and self-disciplined, sentimental and thoughtful, capable and confident—and, I hope, adorable and approachable. I work diligently and persistently, treat my family and friends with sincerity and kindness, and have a deep passion for education and helping others.</p>
        <p data-i18n="home.personal.pastimes">I love reading fiction, watching well-crafted TV dramas and films, and playing games that call for quick reflexes, careful decisions, or mental resilience. I enjoy tennis, badminton, and snooker, as well as cooking, caring for cats, and making things by hand.</p>
      </div>
      <div class="home-music">
        <p data-i18n="home.personal.music">My playlist includes Anson Seabra, Peder Elias, Lauv, Taylor Swift, JVKE, Ed Sheeran, Troye Sivan, Charlie Puth, and Westlife. But if I had to pick just one favorite song…</p>
        <p class="home-favorite">
          <span data-i18n="home.personal.favorite">My all-time favorite</span>
          <cite lang="en">Pasta — New Rules</cite>
        </p>
      </div>
    </div>
  </section>
</div>
