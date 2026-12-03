/* Exchange one offer and one answer through a private channel chosen by the user. */
(() => {
  'use strict';

  const alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  const channelLabel = 'file-bridge-v1';
  const prefix = {offer: 'FB1-I.', answer: 'FB1-R.'};
  const maxText = 65536;

  function pack(type, fields) {
    const bytes = new TextEncoder().encode(JSON.stringify(fields));
    if (bytes.length > 48000) throw new Error('设备网络地址过多，请断开多余的网络适配器后重新创建。');
    const encoded = btoa(String.fromCharCode(...bytes)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
    return prefix[type] + encoded;
  }

  function unpack(text, type) {
    const label = type === 'offer' ? '邀请' : '回执';
    const invalid = () => new Error(`请粘贴完整的备用连接${label}（以 ${prefix[type]} 开头）。`);
    if (typeof text !== 'string' || text.length > maxText) throw invalid();
    const token = text.replace(/\s/g, '');
    if (!token.startsWith(prefix[type])) throw invalid();
    const encoded = token.slice(prefix[type].length);
    if (!/^[\w-]+$/.test(encoded)) throw invalid();
    let data;
    try {
      const binary = atob(encoded.replace(/-/g, '+').replace(/_/g, '/'));
      const bytes = Uint8Array.from(binary, char => char.charCodeAt(0));
      data = JSON.parse(new TextDecoder('utf-8', {fatal: true}).decode(bytes));
    } catch { throw invalid(); }
    if (!data || typeof data.id !== 'string' || !/^[a-f0-9]{32}$/.test(data.id)) throw invalid();
    if (type === 'offer' && (typeof data.code !== 'string' || !/^[A-HJ-NP-Z2-9]{16}$/.test(data.code))) throw invalid();
    if (typeof data.sdp !== 'string' || !/^v=0\r?\n/.test(data.sdp) || !/^a=candidate:/m.test(data.sdp)) throw invalid();
    const media = data.sdp.match(/^m=.*$/gm) || [];
    if (media.length !== 1 || !/^m=application\s/.test(media[0])) throw invalid();
    return data;
  }

  function gather(pc, signal) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(finish, 12000);
      function finish() {
        clearTimeout(timer);
        pc.removeEventListener('icegatheringstatechange', onState);
        signal.removeEventListener('abort', finish);
        const sdp = pc.localDescription?.sdp;
        if (signal.aborted) reject(new Error('备用连接已取消。'));
        else if (!sdp || !/^a=candidate:/m.test(sdp)) reject(new Error('浏览器未提供可用的网络地址。请检查本地网络权限或中转设置，然后重新创建。'));
        else resolve(sdp);
      }
      function onState() { if (pc.iceGatheringState === 'complete') finish(); }
      pc.addEventListener('icegatheringstatechange', onState);
      signal.addEventListener('abort', finish, {once: true});
      if (signal.aborted) finish(); else onState();
    });
  }

  // Some browsers leave an in-flight SDP operation unsettled when its PC closes.
  function untilClosed(task, signal) {
    return new Promise((resolve, reject) => {
      const cancel = () => reject(new Error('备用连接已取消。'));
      signal.addEventListener('abort', cancel, {once: true});
      task.then(resolve, reject).finally(() => signal.removeEventListener('abort', cancel));
      if (signal.aborted) cancel();
    });
  }

  // Expose the same ordered binary/text channel consumed by app.js for both transports.
  function makeTransport(config, host) {
    const pc = new RTCPeerConnection(config);
    const controller = new AbortController();
    const handlers = new Map();
    let channel, opened = false;
    function emit(name, value) { for (const fn of handlers.get(name) || []) fn(value); }
    function close() {
      if (controller.signal.aborted) return;
      controller.abort();
      // Let the SCTP stream reset reach the remote laptop before closing ICE.
      if (channel?.readyState === 'open') {
        const release = setTimeout(() => pc.close(), 1500);
        channel.addEventListener('close', () => { clearTimeout(release); pc.close(); }, {once: true});
        channel.close();
      } else pc.close();
      emit('close'); handlers.clear();
    }
    function bind(dc) {
      if (channel || dc.label !== channelLabel || !dc.ordered || dc.maxRetransmits !== null || dc.maxPacketLifeTime !== null) {
        dc.close(); return;
      }
      channel = dc; dc.binaryType = 'arraybuffer';
      const openedChannel = () => {
        if (!opened && !controller.signal.aborted) { opened = true; emit('open'); }
      };
      dc.addEventListener('open', openedChannel);
      dc.addEventListener('message', event => emit('data', event.data));
      dc.addEventListener('error', () => emit('error', {type: 'data-channel'}));
      dc.addEventListener('close', close);
      if (dc.readyState === 'open') openedChannel();
    }
    pc.addEventListener('iceconnectionstatechange', () => emit('iceStateChanged', pc.iceConnectionState));
    pc.addEventListener('connectionstatechange', () => {
      if (pc.connectionState === 'failed' && !controller.signal.aborted) {
        emit('error', {type: 'negotiation-failed'}); close();
      }
    });
    if (host) bind(pc.createDataChannel(channelLabel, {ordered: true}));
    else pc.addEventListener('datachannel', event => bind(event.channel));
    return {
      peerConnection: pc, signal: controller.signal,
      get dataChannel() { return channel; },
      get open() { return channel?.readyState === 'open'; },
      on(name, fn) {
        if (!handlers.has(name)) handlers.set(name, new Set());
        handlers.get(name).add(fn);
      },
      send(data) { if (channel?.readyState !== 'open') throw new Error('备用连接尚未打开。'); channel.send(data); },
      close
    };
  }

  function pair(config, offer) {
    const host = !offer;
    const code = offer?.code || Array.from(crypto.getRandomValues(new Uint8Array(16)), b => alphabet[b & 31]).join('');
    const id = offer?.id || Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, '0')).join('');
    const conn = makeTransport(config, host), pc = conn.peerConnection;
    let localText, applying = false;
    async function localDescription() {
      if (!host) await pc.setRemoteDescription({type: 'offer', sdp: offer.sdp});
      await pc.setLocalDescription(host ? await pc.createOffer() : await pc.createAnswer());
      const sdp = await gather(pc, conn.signal);
      return host ? pack('offer', {id, code, sdp}) : pack('answer', {id, sdp});
    }
    return {
      code, conn, close: conn.close,
      description() {
        if (conn.signal.aborted) return Promise.reject(new Error('备用连接已结束。'));
        localText ||= untilClosed(localDescription(), conn.signal); return localText;
      },
      async applyAnswer(text) {
        if (!host || applying || pc.signalingState !== 'have-local-offer') throw new Error('请在生成邀请的页面填写回执，每个邀请只能连接一次。');
        const reply = unpack(text, 'answer');
        if (reply.id !== id) throw new Error('回执与当前邀请不匹配，请使用接收方为这次邀请生成的回执。');
        applying = true;
        try { await untilClosed(pc.setRemoteDescription({type: 'answer', sdp: reply.sdp}), conn.signal); }
        finally { applying = false; }
      }
    };
  }

  window.FileBridgeManual = Object.freeze({create: config => pair(config, null), join: (config, text) => pair(config, unpack(text, 'offer'))});
})();
