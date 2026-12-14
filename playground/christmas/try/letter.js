// A trial wraps only a display name. It has no slot, file or key in the real vault.
const ChristmasTrial = (() => {
  'use strict';
  const sample = 'Q-6DbdnfdoHIqmAIVU_TZ4hllLMtrL0SWsDrZnaBJ0-93afRx8gvn2TFgHe_E7-s0IA';
  const encoder = new TextEncoder();
  const normalize = value => value.normalize('NFKC').toUpperCase().replace(/[\s-]+/g, '');
  const valid = token => /^[A-Za-z0-9_-]{60,180}$/.test(token);
  function tokenFor(url) {
    const kind = url.searchParams.get('trial');
    if (kind === 'snow') return sample;
    if (kind === 'card' && valid(url.hash.slice(1))) return url.hash.slice(1);
    return null;
  }

  async function keyFor(password, salt) {
    const input = await crypto.subtle.importKey(
      'raw', encoder.encode(normalize(password)), 'PBKDF2', false, ['deriveKey']
    );
    return crypto.subtle.deriveKey(
      { name: 'PBKDF2', salt, iterations: 600000, hash: 'SHA-256' },
      input, { name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']
    );
  }

  async function seal(name, password) {
    const header = crypto.getRandomValues(new Uint8Array(28));
    const key = await keyFor(password, header.subarray(0, 16));
    const data = await crypto.subtle.encrypt({name:'AES-GCM', iv:header.subarray(16)}, key, encoder.encode(name));
    const bytes = new Uint8Array([...header, ...new Uint8Array(data)]);
    return btoa(String.fromCharCode(...bytes)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  }

  async function read(token, password) {
    if (!valid(token)) return null;
    const bytes = Uint8Array.from(atob(token.replace(/-/g, '+').replace(/_/g, '/')), c => c.charCodeAt(0));
    const key = await keyFor(password, bytes.subarray(0, 16));
    let name;
    try {
      const data = await crypto.subtle.decrypt(
        {name:'AES-GCM', iv:bytes.subarray(16, 28)}, key, bytes.subarray(28)
      );
      name = new TextDecoder('utf-8', {fatal:true}).decode(data).trim();
    } catch {
      return null;
    }
    if (!name || name.length > 24) return null;
    return {
      envelopeRecipient: 'To: ' + name,
      greeting: name + '，圣诞快乐！',
      paragraphs: [
        '刚才点亮树顶那颗星的时候，我偷偷许了个愿。',
        '希望明年下第一场雪时，我们能一起去喝热可可。你的那杯加两颗糖，我的那杯多放一点棉花糖。',
        '在那之前，先把这棵不会融化的圣诞树送给你。'
      ],
      signaturePrefix: '等雪的人，',
      signatureName: '文哲',
      date: '2026 年圣诞',
      video: null
    };
  }
  return { seal, read, tokenFor, normalize };
})();
