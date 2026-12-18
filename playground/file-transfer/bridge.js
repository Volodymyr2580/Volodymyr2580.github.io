/* A private two-device invitation. Signaling and relay packets share a
   directional authenticated stream. The invitation secret stays in the URL fragment. */
(() => {
  'use strict';
  const utf8 = new TextEncoder(), decode = new TextDecoder('utf-8', {fatal: true});
  const bytes = s => utf8.encode(s);
  const hex = a => Array.from(new Uint8Array(a), b => b.toString(16).padStart(2, '0')).join('');
  const alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  const subtle = window.crypto.subtle;

  function connect({host, code, token, relayOnly, waiting, pairing, failure}) {
    if (location.origin !== 'https://volodymyr.cn' || !subtle) throw new Error('请在北京站打开跨网邀请。');
    const socket = new WebSocket('wss://volodymyr.cn/bridge/v1');
    socket.binaryType = 'arraybuffer';
    const handlers = new Map(), localSalt = crypto.getRandomValues(new Uint8Array(32));
    let closed = false, mode, paired = false, outKey, inKey, sent = 0, received = 0;
    let outgoing = Promise.resolve(), incoming = Promise.resolve(), queued = 0;
    let pc, dc, remoteOpen = false, deadline, chosen = false;
    const candidates = [], early = [];
    const emit = (event, value) => { for (const fn of handlers.get(event) || []) fn(value); };
    function close() {
      if (closed) return;
      closed = true;
      clearTimeout(deadline);
      dc?.close(); pc?.close(); socket.close(); emit('close'); handlers.clear();
    }
    function fail(message = '跨网连接中断，请重新创建邀请。') {
      if (!closed) { failure(message); close(); }
    }
    socket.onclose = event => {
      if (closed || mode === 'direct') return;
      fail(({4403:'创建口令不正确，请重新输入。',4404:'邀请已失效或已有设备加入。',4429:'中转正在使用中，请稍后重试。'})[event.code]);
    };
    socket.onopen = async () => {
      try {
        const room = hex(await subtle.digest('SHA-256', bytes('file-bridge:room:v1:' + code)));
        if (!closed) socket.send(JSON.stringify({role:host ? 'create':'join', room, token:host ? token : undefined}));
      } catch { fail(); }
      finally { token = ''; }
    };

    async function derive(remote) {
      const salt = new Uint8Array(64);
      salt.set(localSalt, host ? 0 : 32); salt.set(new Uint8Array(remote), host ? 32 : 0);
      const base = await subtle.importKey('raw', bytes(code), 'HKDF', false, ['deriveKey']);
      const key = (sender, usage) => subtle.deriveKey({
        name:'HKDF', hash:'SHA-256', salt, info:bytes('file-bridge:v1:' + (sender ? 'host' : 'guest'))
      }, base, {name:'AES-GCM',length:256}, false, [usage]);
      [outKey, inKey] = await Promise.all([key(host, 'encrypt'), key(!host, 'decrypt')]);
    }
    // Both devices generate fresh salt. Each direction has a separate key and ordered counter.
    function cipher(index) {
      if (!Number.isSafeInteger(index)) throw new Error('Packet limit');
      const iv = new Uint8Array(12), v = new DataView(iv.buffer);
      v.setUint32(4, Math.floor(index / 4294967296)); v.setUint32(8, index >>> 0);
      return {name:'AES-GCM', iv};
    }
    function write(kind, data) {
      if (closed || !outKey) return;
      const content = typeof data === 'string' ? bytes(data) : new Uint8Array(data);
      const packet = new Uint8Array(1 + content.byteLength);
      packet[0] = kind; packet.set(content, 1);
      if (packet.length > 32752 || queued > 2097152) return fail();
      queued += packet.length;
      outgoing = outgoing.then(async () => {
        if (closed) return;
        const encrypted = await subtle.encrypt(cipher(sent++), outKey, packet);
        if (!closed) socket.send(encrypted);
        queued -= packet.length;
      }).catch(() => fail());
    }
    const signal = data => write(0, JSON.stringify(data));
    function activate(value) {
      if (mode || closed) return;
      clearTimeout(deadline); mode = value;
      if (mode === 'relay') { dc?.close(); pc?.close(); }
      emit('open');
      if (mode === 'direct') for (const frame of early) emit('data', frame);
      early.length = 0;
    }
    function select(value) {
      if (!host || closed || chosen) return;
      chosen = true;
      signal({use:value});
      activate(value);
    }
    function directReady() {
      if (host && remoteOpen && dc?.readyState === 'open') select('direct');
    }
    function bind(channel) {
      if (dc || closed || mode || channel.label !== 'bridge-v1') { channel.close(); return; }
      dc = channel; dc.binaryType = 'arraybuffer';
      dc.onopen = () => {
        if (mode || closed) return;
        if (!host) signal({open:true});
        directReady();
      };
      if (dc.readyState === 'open') dc.onopen();
      dc.onmessage = e => {
        if (mode === 'direct') emit('data', e.data);
        else if (!mode && early.length < 3) early.push(e.data);
        else if (!mode) fail();
      };
      dc.onclose = dc.onerror = () => { if (mode === 'direct') close(); };
    }
    function makePC() {
      pc = new RTCPeerConnection({iceServers:[{urls:'stun:stun.cloudflare.com:3478'}]});
      pc.onicecandidate = e => { if (!mode && e.candidate) signal({ice:e.candidate}); };
      pc.ondatachannel = e => bind(e.channel);
    }
    async function offer() {
      if (relayOnly || !window.RTCPeerConnection) return select('relay');
      deadline = setTimeout(() => select('relay'), 5000);
      try {
        makePC(); bind(pc.createDataChannel('bridge-v1'));
        await pc.setLocalDescription(await pc.createOffer());
        if (!mode) signal({sdp:pc.localDescription});
      } catch { select('relay'); }
    }
    async function negotiate(m) {
      if (mode) return;
      if (!host && (m.use === 'relay' || m.use === 'direct')) {
        if (m.use === 'direct' && dc?.readyState !== 'open') throw new Error('Unavailable channel');
        activate(m.use); return;
      }
      try {
        if (host && m.fallback) return select('relay');
        if (host && m.open) { remoteOpen = true; directReady(); return; }
        if (m.ice) {
          if (pc?.remoteDescription) await pc.addIceCandidate(m.ice);
          else if (candidates.length < 100) candidates.push(m.ice);
        } else if (m.sdp) {
          if (!host && !pc) makePC();
          await pc.setRemoteDescription(m.sdp);
          for (const candidate of candidates.splice(0)) await pc.addIceCandidate(candidate);
          if (!host) {
            await pc.setLocalDescription(await pc.createAnswer());
            if (!mode) signal({sdp:pc.localDescription});
          }
        }
      } catch { if (host) select('relay'); else signal({fallback:true}); }
    }
    async function read(frame) {
      if (closed || mode === 'direct') return;
      if (!paired && host && frame === 'waiting') { waiting(); return; }
      if (!paired && frame === 'paired') {
        paired = true; pairing(); socket.send(localSalt); return;
      }
      if (!paired || !(frame instanceof ArrayBuffer)) throw new Error('Unexpected packet');
      if (!inKey) {
        if (frame.byteLength !== 32) throw new Error('Invalid salt');
        await derive(frame);
        if (host && !closed) await offer();
        return;
      }
      const packet = new Uint8Array(await subtle.decrypt(cipher(received++), inKey, frame));
      if (packet[0] === 0) return negotiate(JSON.parse(decode.decode(packet.subarray(1))));
      if (mode !== 'relay' || ![1,2].includes(packet[0])) throw new Error('Unexpected data');
      emit('data', packet[0] === 1 ? decode.decode(packet.subarray(1)) : packet.buffer.slice(1));
    }
    socket.onmessage = e => {
      incoming = incoming.then(() => read(e.data)).catch(() => fail('跨网邀请验证失败，请重新创建。'));
    };
    return {
      get open() { return !closed && !!mode; },
      get route() { return mode; },
      get dataChannel() { return mode === 'direct' ? dc : {bufferedAmount: socket.bufferedAmount + queued}; },
      on(name, fn) { if (!handlers.has(name)) handlers.set(name, []); handlers.get(name).push(fn); },
      send(data) {
        if (!mode || closed) throw new Error('尚未连接。');
        if (mode === 'direct') dc.send(data);
        else write(typeof data === 'string' ? 1 : 2, data);
      },
      close
    };
  }
  window.FileBridgePrivate = {
    connect,
    generate: () => 'BJ' + Array.from(crypto.getRandomValues(new Uint8Array(28)), b => alphabet[b & 31]).join('')
  };
})();
