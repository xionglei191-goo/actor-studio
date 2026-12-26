/**
 * Actor Studio — UE5 Pixel Streaming 2 WebRTC Viewport Client
 *
 * Contract (PROJECT.md § 5.3):
 *   mountPixelStreamingViewport({
 *     container,
 *     videoEl,
 *     signallingUrl = 'ws://127.0.0.1:8888',
 *     onAttentionClick,
 *     onStatus,
 *     attentionEndpoint = '/api/attention',
 *     forwardHttp = true,
 *   }) -> { connect(), disconnect(), sendAttentionClick(u, v, opts), setCameraPreset(name), destroy() }
 *
 * Invariant: Zero network side effects on module import or mount().
 * No WebSocket, fetch, or RTCPeerConnection is created until connect() is called.
 */

function clamp01(val, fallback = 0.5) {
  if (typeof val === 'boolean' || val === null || val === undefined || val === '') {
    return fallback;
  }
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  if (n <= 0) return 0;
  if (n >= 1) return 1;
  return n;
}

function isValidNonNegativeNumber(v) {
  return typeof v === 'number' && Number.isFinite(v) && v >= 0;
}

function sanitizeTelemetry(msg) {
  if (!msg || typeof msg !== 'object') return null;

  const out = {};
  let hasAny = false;

  if (isValidNonNegativeNumber(msg.fps)) {
    out.fps = Math.round(msg.fps * 10) / 10;
    hasAny = true;
  }
  if (isValidNonNegativeNumber(msg.qp)) {
    out.qp = Math.round(msg.qp * 10) / 10;
    hasAny = true;
  }
  if (isValidNonNegativeNumber(msg.rtt_ms)) {
    out.rtt_ms = Math.round(msg.rtt_ms * 10) / 10;
    hasAny = true;
  }
  if (isValidNonNegativeNumber(msg.seq)) {
    out.seq = Math.floor(msg.seq);
    hasAny = true;
  }
  if (typeof msg.focus === 'string') {
    const trimmed = msg.focus.trim();
    if (trimmed && trimmed !== 'NaN' && trimmed !== 'undefined' && trimmed !== 'null') {
      out.focus = trimmed;
      hasAny = true;
    }
  }

  if (!hasAny) return null;

  const parts = [];
  if (out.fps !== undefined) parts.push(`${out.fps} fps`);
  if (out.qp !== undefined) parts.push(`QP ${out.qp}`);
  if (out.rtt_ms !== undefined) parts.push(`${out.rtt_ms} ms`);
  if (out.focus !== undefined) parts.push(`focus ${out.focus}`);
  out.text = parts.join(' · ');
  return out;
}

export function mountPixelStreamingViewport({
  container,
  videoEl,
  signallingUrl = 'ws://127.0.0.1:8888',
  onAttentionClick,
  onStatus,
  attentionEndpoint = '/api/attention',
  forwardHttp = true,
  jsonDataChannel = true,
} = {}) {
  if (!videoEl) {
    throw new Error('mountPixelStreamingViewport requires a videoEl element');
  }

  let destroyed = false;
  let activeSession = 0;
  let ws = null;
  let pc = null;
  let dc = null;
  let peerOptions = { iceServers: [] };
  let subscribedStreamerId = null;
  let pendingRemoteCandidates = [];
  let pingTimer = null;
  let discoveryTimer = null;
  let iceGraceTimer = null;
  let iceCheckingTimer = null;
  let dcFallbackTimer = null;
  let resizeObserver = null;
  let lastResizeKey = '';
  let lastTouchTimestamp = 0;

  function emitStatus(state, message, extra = {}) {
    if (destroyed) return;
    try {
      onStatus?.({ state, message, ...extra });
    } catch {
      // Never propagate user callback errors into WebRTC handlers.
    }
  }

  function clearTimers() {
    if (discoveryTimer !== null) {
      clearTimeout(discoveryTimer);
      discoveryTimer = null;
    }
    if (pingTimer !== null) {
      clearInterval(pingTimer);
      pingTimer = null;
    }
    if (iceGraceTimer !== null) {
      clearTimeout(iceGraceTimer);
      iceGraceTimer = null;
    }
    if (iceCheckingTimer !== null) {
      clearTimeout(iceCheckingTimer);
      iceCheckingTimer = null;
    }
    if (dcFallbackTimer !== null) {
      clearTimeout(dcFallbackTimer);
      dcFallbackTimer = null;
    }
  }

  function stopResizeObserver() {
    if (resizeObserver) {
      try {
        resizeObserver.disconnect();
      } catch {
        // Ignore observer teardown errors.
      }
      resizeObserver = null;
    }
    lastResizeKey = '';
  }

  function teardownConnection() {
    activeSession += 1;
    clearTimers();
    stopResizeObserver();
    subscribedStreamerId = null;
    pendingRemoteCandidates = [];

    if (dc) {
      try {
        dc.onopen = null;
        dc.onclose = null;
        dc.onerror = null;
        dc.onmessage = null;
        dc.close();
      } catch {
        // Ignore DataChannel close errors.
      }
      dc = null;
    }

    if (pc) {
      try {
        pc.ontrack = null;
        pc.onicecandidate = null;
        pc.ondatachannel = null;
        pc.oniceconnectionstatechange = null;
        pc.onconnectionstatechange = null;
        pc.close();
      } catch {
        // Ignore RTCPeerConnection close errors.
      }
      pc = null;
    }

    if (ws) {
      try {
        ws.onopen = null;
        ws.onmessage = null;
        ws.onerror = null;
        ws.onclose = null;
        ws.close();
      } catch {
        // Ignore WebSocket close errors.
      }
      ws = null;
    }

    try {
      videoEl.pause?.();
      videoEl.srcObject = null;
    } catch {
      // Ignore video element reset errors.
    }
  }

  function sendWsJson(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
      return true;
    }
    return false;
  }

  function sendDcJson(payload) {
    if (!jsonDataChannel) return false;
    if (dc && dc.readyState === 'open') {
      try {
        dc.send(JSON.stringify(payload));
        return true;
      } catch {
        return false;
      }
    }
    return false;
  }

  function emitViewportResize() {
    if (!jsonDataChannel) return;
    const target = container || videoEl;
    if (!target || !dc || dc.readyState !== 'open') return;
    const rect = target.getBoundingClientRect();
    const width = Math.max(0, Math.round(rect.width));
    const height = Math.max(0, Math.round(rect.height));
    const dpr = typeof window !== 'undefined' && Number.isFinite(window.devicePixelRatio)
      ? window.devicePixelRatio
      : 1;
    if (width <= 0 || height <= 0) return;
    const key = `${width}x${height}@${dpr}`;
    if (key === lastResizeKey) return;
    lastResizeKey = key;
    sendDcJson({
      type: 'viewportResize',
      width,
      height,
      dpr,
      timestamp_ms: Date.now(),
    });
  }

  function startResizeObserver() {
    stopResizeObserver();
    if (typeof ResizeObserver === 'undefined') return;
    const target = container || videoEl;
    if (!target) return;
    resizeObserver = new ResizeObserver(() => {
      emitViewportResize();
    });
    resizeObserver.observe(target);
  }

  function handleDataChannelMessage(raw) {
    let text = '';
    if (typeof raw === 'string') {
      text = raw.trim();
    } else if (raw instanceof ArrayBuffer) {
      try {
        text = new TextDecoder().decode(raw).trim();
      } catch {
        return;
      }
    } else {
      return;
    }
    if (!text) return;

    let msg;
    try {
      msg = JSON.parse(text);
    } catch {
      return;
    }
    if (!msg || typeof msg !== 'object') return;

    if (
      msg.type === 'telemetry'
      || msg.fps !== undefined
      || msg.qp !== undefined
      || msg.rtt_ms !== undefined
      || msg.focus !== undefined
    ) {
      const telemetry = sanitizeTelemetry(msg);
      if (telemetry) {
        emitStatus('telemetry', telemetry.text || 'Telemetry active', { telemetry });
      }
    }
  }

  function attachDataChannel(channel, session) {
    if (!channel || session !== activeSession || destroyed) return;
    if (dc && dc !== channel) {
      if (dc.label === 'cirrus' && channel.label !== 'cirrus') {
        return;
      }
      try {
        dc.onopen = null;
        dc.onclose = null;
        dc.onerror = null;
        dc.onmessage = null;
        dc.close();
      } catch {
        // Ignore previous fallback channel cleanup.
      }
    }
    dc = channel;
    dc.onopen = () => {
      if (session !== activeSession || destroyed) return;
      if (dcFallbackTimer !== null) {
        clearTimeout(dcFallbackTimer);
        dcFallbackTimer = null;
      }
      emitViewportResize();
    };
    dc.onmessage = ev => {
      if (session !== activeSession || destroyed) return;
      handleDataChannelMessage(ev.data);
    };
    dc.onerror = () => {
      // DataChannel errors should not crash the viewport.
    };
    dc.onclose = () => {
      if (dc === channel) {
        dc = null;
      }
    };
    if (dc.readyState === 'open') {
      emitViewportResize();
    }
  }

  async function flushPendingCandidates(session) {
    if (!pc || !pc.remoteDescription || session !== activeSession) return;
    const queue = pendingRemoteCandidates;
    pendingRemoteCandidates = [];
    for (const candidate of queue) {
      if (session !== activeSession || !pc) return;
      try {
        await pc.addIceCandidate(candidate);
      } catch {
        // Ignore stale or incompatible ICE candidates.
      }
    }
  }

  function ensurePeerConnection(session) {
    if (pc) return pc;
    const options = peerOptions && typeof peerOptions === 'object'
      ? peerOptions
      : { iceServers: [] };
    const peer = new RTCPeerConnection(options);
    pc = peer;

    peer.ontrack = ev => {
      if (session !== activeSession || destroyed) return;
      let stream = videoEl.srcObject instanceof MediaStream ? videoEl.srcObject : null;
      if (!stream) {
        stream = new MediaStream();
        videoEl.srcObject = stream;
      }
      if (ev.track) {
        for (const existing of stream.getTracks()) {
          if (existing.kind === ev.track.kind && existing.id !== ev.track.id) {
            stream.removeTrack(existing);
          }
        }
        if (!stream.getTracks().some(t => t.id === ev.track.id)) {
          stream.addTrack(ev.track);
        }
      }
      videoEl.playsInline = true;
      videoEl.autoplay = true;
      const playPromise = videoEl.play?.();
      if (playPromise && typeof playPromise.catch === 'function') {
        playPromise.catch(() => {
          if (session !== activeSession || destroyed) return;
          videoEl.muted = true;
          videoEl.play?.().catch(() => {});
        });
      }
      if (peer.iceConnectionState === 'connected' || peer.iceConnectionState === 'completed') {
        emitStatus('connected', 'Pixel Streaming 2 WebRTC active');
      } else {
        emitStatus('connecting', 'Media track attached, negotiating ICE');
      }
    };

    peer.onicecandidate = ev => {
      if (session !== activeSession || destroyed) return;
      if (ev.candidate) {
        sendWsJson({
          type: 'iceCandidate',
          candidate: ev.candidate,
          ...(subscribedStreamerId ? { streamerId: subscribedStreamerId } : {}),
        });
      }
    };

    peer.ondatachannel = ev => {
      attachDataChannel(ev.channel, session);
    };

    const armIceCheckingTimeout = () => {
      if (iceCheckingTimer !== null) return;
      iceCheckingTimer = setTimeout(() => {
        iceCheckingTimer = null;
        if (session !== activeSession || destroyed || !pc) return;
        const st = pc.iceConnectionState;
        if (st !== 'connected' && st !== 'completed') {
          emitStatus('error', `WebRTC ICE negotiation failed (${st})`, { iceState: st });
        }
      }, 2200);
    };

    const handleIceOrConnState = () => {
      if (session !== activeSession || destroyed || !pc) return;
      const iceState = pc.iceConnectionState;
      const connState = pc.connectionState;

      if (iceState === 'connected' || iceState === 'completed' || connState === 'connected') {
        if (iceGraceTimer !== null) {
          clearTimeout(iceGraceTimer);
          iceGraceTimer = null;
        }
        if (iceCheckingTimer !== null) {
          clearTimeout(iceCheckingTimer);
          iceCheckingTimer = null;
        }
        emitStatus('connected', 'Pixel Streaming 2 WebRTC active', { iceState, connState });
        if (!dc && dcFallbackTimer === null && pc.sctp) {
          dcFallbackTimer = setTimeout(() => {
            dcFallbackTimer = null;
            if (session !== activeSession || destroyed || !pc || dc) return;
            try {
              const fallbackChannel = pc.createDataChannel('cirrus');
              attachDataChannel(fallbackChannel, session);
            } catch {
              // Ignore if peer cannot open fallback channel.
            }
          }, 500);
        }
        return;
      }

      if (iceState === 'checking' || connState === 'connecting') {
        armIceCheckingTimeout();
        return;
      }

      if (iceState === 'failed' || connState === 'failed') {
        if (iceGraceTimer !== null) {
          clearTimeout(iceGraceTimer);
          iceGraceTimer = null;
        }
        if (iceCheckingTimer !== null) {
          clearTimeout(iceCheckingTimer);
          iceCheckingTimer = null;
        }
        emitStatus('error', 'WebRTC ICE connection failed', { iceState, connState });
        return;
      }

      if (iceState === 'disconnected' && iceGraceTimer === null) {
        iceGraceTimer = setTimeout(() => {
          iceGraceTimer = null;
          if (session !== activeSession || destroyed || !pc) return;
          if (pc.iceConnectionState === 'disconnected' || pc.iceConnectionState === 'failed') {
            emitStatus('error', 'WebRTC ICE connection lost', {
              iceState: pc.iceConnectionState,
            });
          }
        }, 1800);
      }
    };

    peer.oniceconnectionstatechange = handleIceOrConnState;
    peer.onconnectionstatechange = handleIceOrConnState;

    return peer;
  }

  async function handleSignallingMessage(raw, session) {
    if (session !== activeSession || destroyed) return;
    let msg;
    try {
      msg = JSON.parse(String(raw));
    } catch {
      return;
    }
    if (!msg || typeof msg !== 'object') return;

    switch (msg.type) {
      case 'config': {
        if (msg.peerConnectionOptions && typeof msg.peerConnectionOptions === 'object') {
          peerOptions = msg.peerConnectionOptions;
        }
        ensurePeerConnection(session);
        break;
      }
      case 'streamerList': {
        if (discoveryTimer !== null) {
          clearTimeout(discoveryTimer);
          discoveryTimer = null;
        }
        const ids = Array.isArray(msg.ids) ? msg.ids.filter(Boolean) : [];
        if (ids.length > 0 && !subscribedStreamerId) {
          subscribedStreamerId = ids[0];
          sendWsJson({ type: 'subscribe', streamerId: subscribedStreamerId });
          emitStatus('subscribing', `Subscribing to ${subscribedStreamerId}`);
        } else if (ids.length === 0 && !subscribedStreamerId) {
          // The relay may accept players before UE has registered. Some relay
          // versions only return snapshots in response to an explicit query.
          discoveryTimer = setTimeout(() => {
            discoveryTimer = null;
            if (session !== activeSession || destroyed || subscribedStreamerId) return;
            sendWsJson({ type: 'listStreamers' });
          }, 1500);
          emitStatus('waiting', 'Waiting for UE5 streamer');
        }
        break;
      }
      case 'offer': {
        if (!msg.sdp) return;
        const peer = ensurePeerConnection(session);
        try {
          if (peer.signalingState === 'have-local-offer') {
            await peer.setLocalDescription({ type: 'rollback' }).catch(() => {});
          }
          if (session !== activeSession || destroyed) return;
          await peer.setRemoteDescription({ type: 'offer', sdp: msg.sdp });
          if (session !== activeSession || destroyed) return;
          await flushPendingCandidates(session);
          const answer = await peer.createAnswer();
          if (session !== activeSession || destroyed) return;
          await peer.setLocalDescription(answer);
          if (session !== activeSession || destroyed) return;
          sendWsJson({
            type: 'answer',
            sdp: answer.sdp,
            ...(subscribedStreamerId ? { streamerId: subscribedStreamerId } : {}),
          });
          if (peer.iceConnectionState !== 'connected' && peer.iceConnectionState !== 'completed' && iceCheckingTimer === null) {
            iceCheckingTimer = setTimeout(() => {
              iceCheckingTimer = null;
              if (session !== activeSession || destroyed || !pc) return;
              const st = pc.iceConnectionState;
              if (st !== 'connected' && st !== 'completed') {
                emitStatus('error', `WebRTC ICE negotiation failed (${st})`, { iceState: st });
              }
            }, 2200);
          }
        } catch (err) {
          emitStatus('error', `WebRTC offer handling failed: ${err?.message || err}`);
        }
        break;
      }
      case 'answer': {
        if (!msg.sdp) return;
        const peer = ensurePeerConnection(session);
        try {
          await peer.setRemoteDescription({ type: 'answer', sdp: msg.sdp });
          if (session !== activeSession || destroyed) return;
          await flushPendingCandidates(session);
        } catch (err) {
          emitStatus('error', `WebRTC answer handling failed: ${err?.message || err}`);
        }
        break;
      }
      case 'iceCandidate': {
        if (!msg.candidate) return;
        const peer = ensurePeerConnection(session);
        if (peer.remoteDescription) {
          await peer.addIceCandidate(msg.candidate).catch(() => {});
        } else {
          pendingRemoteCandidates.push(msg.candidate);
        }
        break;
      }
      case 'ping': {
        sendWsJson({ type: 'pong', time: msg.time ?? Date.now() });
        break;
      }
      case 'streamerDisconnected': {
        subscribedStreamerId = null;
        emitStatus('disconnected', 'UE5 streamer disconnected');
        break;
      }
      case 'error': {
        emitStatus('error', String(msg.message || 'Signalling error'));
        break;
      }
      default:
        break;
    }
  }

  function connect() {
    if (destroyed) {
      throw new Error('Cannot connect a destroyed Pixel Streaming viewport');
    }
    teardownConnection();
    const session = activeSession;
    emitStatus('connecting', `Connecting to ${signallingUrl}`);
    if (jsonDataChannel) startResizeObserver();

    let socket;
    try {
      socket = new WebSocket(signallingUrl);
    } catch (err) {
      emitStatus('offline', `Invalid or unreachable signalling URL: ${err?.message || err}`);
      return;
    }
    ws = socket;

    socket.onopen = () => {
      if (session !== activeSession || destroyed) return;
      emitStatus('signalling', 'Signalling connected');
      sendWsJson({ type: 'listStreamers' });
      pingTimer = setInterval(() => {
        if (session !== activeSession || destroyed) return;
        sendWsJson({ type: 'ping', time: Date.now() });
      }, 15000);
    };

    socket.onmessage = ev => {
      handleSignallingMessage(ev.data, session);
    };

    socket.onerror = () => {
      if (session !== activeSession || destroyed) return;
      emitStatus('offline', `Signalling server offline (${signallingUrl})`);
    };

    socket.onclose = ev => {
      if (session !== activeSession || destroyed) return;
      clearTimers();
      emitStatus('offline', `Signalling disconnected (code ${ev.code || 1006})`);
    };
  }

  function disconnect() {
    teardownConnection();
    if (!destroyed) {
      emitStatus('disconnected', 'Pixel Streaming disconnected');
    }
  }

  function sendAttentionClick(u, v, opts = {}) {
    if (destroyed) return null;
    const cu = clamp01(u, 0.5);
    const cv = clamp01(v, 0.5);
    const timestamp_ms = Date.now();

    const extraOpts = {};
    if (opts && typeof opts === 'object') {
      for (const [k, val] of Object.entries(opts)) {
        if (k === 'u' || k === 'v' || k === 'forwardHttp' || k === 'attentionEndpoint') continue;
        extraOpts[k] = val;
      }
    }

    const dcPayload = {
      type: 'attentionClick',
      u: cu,
      v: cv,
      timestamp_ms,
      ...extraOpts,
    };
    const sentDc = sendDcJson(dcPayload);

    const targetEndpoint = opts?.attentionEndpoint || attentionEndpoint;
    const shouldForwardHttp = (opts?.forwardHttp ?? forwardHttp) !== false
      && Boolean(targetEndpoint)
      && typeof fetch === 'function';

    try {
      onAttentionClick?.({
        u: cu,
        v: cv,
        timestamp_ms,
        sentDc,
        ...extraOpts,
        attentionPosted: shouldForwardHttp,
      });
    } catch {
      // Ignore callback errors.
    }

    if (shouldForwardHttp) {
      const salience = typeof opts?.salience === 'number' && Number.isFinite(opts.salience)
        ? Math.min(1, Math.max(0, opts.salience))
        : 0.85;
      const duration_s = typeof opts?.duration_s === 'number' && Number.isFinite(opts.duration_s) && opts.duration_s > 0
        ? opts.duration_s
        : 2.5;
      const label = typeof opts?.label === 'string' && opts.label
        ? opts.label
        : 'ps2_viewport_click';
      const worldTarget = [
        Number(((cu - 0.5) * 0.8).toFixed(4)),
        Number((1.55 + (0.5 - cv) * 0.5).toFixed(4)),
        0.92,
      ];

      fetch(targetEndpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          type: 'attention',
          target: worldTarget,
          space: 'world',
          salience,
          duration_s,
          label,
        }),
      }).catch(() => {});
    }

    return { u: cu, v: cv, sentDc, timestamp_ms, attentionPosted: shouldForwardHttp };
  }

  function setCameraPreset(name) {
    if (destroyed) return false;
    const preset = typeof name === 'string' && name.trim() ? name.trim() : 'default';
    return sendDcJson({
      type: 'cameraPreset',
      preset,
      timestamp_ms: Date.now(),
    });
  }

  function mapClientCoordsToUv(clientX, clientY) {
    const rect = videoEl.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) {
      return { u: 0.5, v: 0.5 };
    }
    const rawU = (clientX - rect.left) / rect.width;
    const rawV = (clientY - rect.top) / rect.height;
    return {
      u: clamp01(rawU, 0.5),
      v: clamp01(rawV, 0.5),
    };
  }

  function onVideoClick(ev) {
    if (destroyed) return;
    if (typeof performance !== 'undefined' && performance.now() - lastTouchTimestamp < 350) {
      return;
    }
    const { u, v } = mapClientCoordsToUv(ev.clientX, ev.clientY);
    sendAttentionClick(u, v, { input: 'pointer' });
  }

  function onVideoTouchEnd(ev) {
    if (destroyed) return;
    const touch = ev.changedTouches && ev.changedTouches[0];
    if (!touch) return;
    lastTouchTimestamp = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const { u, v } = mapClientCoordsToUv(touch.clientX, touch.clientY);
    sendAttentionClick(u, v, { input: 'touch' });
  }

  videoEl.addEventListener('click', onVideoClick);
  videoEl.addEventListener('touchend', onVideoTouchEnd, { passive: true });

  function destroy() {
    if (destroyed) return;
    videoEl.removeEventListener('click', onVideoClick);
    videoEl.removeEventListener('touchend', onVideoTouchEnd);
    teardownConnection();
    destroyed = true;
    try {
      onStatus?.({ state: 'destroyed', message: 'Pixel Streaming viewport destroyed' });
    } catch {
      // Ignore callback error.
    }
  }

  return {
    connect,
    disconnect,
    sendAttentionClick,
    setCameraPreset,
    destroy,
  };
}
