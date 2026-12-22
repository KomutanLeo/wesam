(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const I = window.KALAM_I18N;
  const P = new URLSearchParams(location.search);
  const inApp = P.get('app') === '1' || /KalamApp/.test(navigator.userAgent);
  let lang = P.get('lang') || localStorage.getItem('kalam_lang');
  let key = P.get('k') || localStorage.getItem('kalam_key') || '';
  if (P.get('k')) localStorage.setItem('kalam_key', key);
  const t = (k, a = {}) => { let s = (I[lang] && I[lang][k]) || I.tr[k] || k; for (const [x, v] of Object.entries(a)) s = s.split(`{${x}}`).join(v); return s; };
  const dur = (s) => { s = Math.round(s); const m = Math.floor(s / 60), x = s % 60; return m ? `${m} ${t('min')} ${x} ${t('sec')}` : `${x} ${t('sec')}`; };
  const api = (path, opt = {}) => fetch(path, { ...opt, headers: { ...(opt.headers || {}), 'X-Kalam-Key': key } });
  const kq = () => (key ? `?k=${encodeURIComponent(key)}` : '');

  function applyLang() {
    document.documentElement.lang = lang; document.documentElement.dir = I[lang].dir;
    document.querySelectorAll('[data-t]').forEach((e) => { e.textContent = t(e.dataset.t); });
    $('langBtn').textContent = t('lang'); $('langBtn').hidden = false; $('langView').hidden = true; $('mainView').hidden = false;
    health();
  }
  document.querySelectorAll('[data-lang]').forEach((b) => b.onclick = () => { lang = b.dataset.lang; localStorage.setItem('kalam_lang', lang); applyLang(); });
  $('langBtn').onclick = () => { $('mainView').hidden = true; $('langView').hidden = false; };
  if (!lang || !I[lang]) { const n = (navigator.language || '').slice(0, 2); lang = I[n] ? n : null; }
  if (lang) applyLang(); else $('langView').hidden = false;

  const q = P.get('url') || P.get('v');
  if (q) $('url').value = q;
  // Android'de Chrome'dan açıldıysa: bu sunucuyu Kalam uygulamasına bağlayan düğme
  if (!inApp && /Android/i.test(navigator.userAgent)) {
    const a = $('openApp');
    a.href = `intent://server?u=${encodeURIComponent(location.origin)}${key ? '&k=' + encodeURIComponent(key) : ''}` +
      `#Intent;scheme=kalam;package=com.kalam.app;S.browser_fallback_url=${encodeURIComponent('https://github.com/KomutanLeo/wesam/raw/main/Kalam.apk')};end`;
    a.hidden = false;
  }
  let autoStarted = false;

  async function health() {
    try {
      const h = await (await fetch('/api/health')).json();
      $('pwCard').hidden = !(h.password && !key);
      $('server').textContent = h.ready ? t('server_ready', { g: (h.gpu || 'CPU') + (h.fp16 ? ' · fp16' : '') }) : t('server_loading');
      if (!h.ready) setTimeout(health, 3000);
      else if (P.get('auto') === '1' && q && !autoStarted) { autoStarted = true; $('start').click(); } // uygulamadan paylaşılan link
    } catch (e) { $('server').textContent = t('server_down'); setTimeout(health, 5000); }
  }
  $('pwOk').onclick = () => { key = $('pw').value; localStorage.setItem('kalam_key', key); $('pwCard').hidden = true; };
  $('paste').onclick = async () => { try { $('url').value = (await navigator.clipboard.readText()).trim(); } catch (e) { $('url').focus(); } };
  let file = null;
  $('file').onchange = () => { file = $('file').files[0] || null; $('fileName').textContent = file ? `${file.name} · ${(file.size / 1048576).toFixed(1)} MB` : ''; if (file) $('url').value = ''; };
  $('url').oninput = () => { if ($('url').value) { file = null; $('file').value = ''; $('fileName').textContent = ''; } };

  // ------------------------------------------------------------------ canlı oynatıcı
  // Görüntü sessiz oynar; temiz ses 20 sn'lik parçalar halinde gelir ve görüntünün saatine göre yerleştirilir.
  const L = { ac: null, gain: null, media: null, job: null, P: 20, pieces: 0, done: false, total: 0,
    bytes: new Map(), loading: new Set(), bufs: new Map(), decoding: new Set(), nodes: new Map(),
    stalled: false, ownAudio: false, startedAt: 0, timer: null };
  window.__kalamLive = L; // tanı için

  function ensureAC() {
    if (!L.ac) {
      L.ac = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'playback' });
      L.gain = L.ac.createGain(); L.gain.connect(L.ac.destination);
    }
    if (L.ac.state !== 'running') L.ac.resume().catch(() => {});
  }
  function resetLive() {
    stopAll(); clearInterval(L.timer);
    if (L.media) { L.media.pause(); L.media.removeAttribute('src'); L.media.load(); }
    Object.assign(L, { media: null, job: null, pieces: 0, done: false, stalled: false, startedAt: 0 });
    L.bytes.clear(); L.loading.clear(); L.bufs.clear(); L.decoding.clear();
  }
  function stopAll() {
    for (const n of L.nodes.values()) { try { n.src.stop(); } catch (e) { /* zaten durdu */ } n.src.disconnect(); }
    L.nodes.clear();
  }
  const readySec = () => (L.done ? Infinity : L.pieces * L.P);

  function fetchPieces() {
    for (let k = 0; k < L.pieces; k++) {
      if (L.bytes.has(k) || L.loading.has(k) || L.loading.size >= 3) continue;
      L.loading.add(k);
      const id = L.job;
      api(`/api/jobs/${id}/piece/${k}`).then((r) => (r.ok ? r.arrayBuffer() : null)).then((b) => {
        if (L.job !== id) return;
        L.loading.delete(k); if (b) { L.bytes.set(k, b); schedule(); fetchPieces(); }
      }).catch(() => L.loading.delete(k));
    }
  }
  function decode(k) {
    if (L.bufs.has(k) || L.decoding.has(k) || !L.bytes.has(k)) return;
    L.decoding.add(k);
    const id = L.job;
    L.ac.decodeAudioData(L.bytes.get(k).slice(0)).then((b) => {
      if (L.job !== id) return;
      L.decoding.delete(k); L.bufs.set(k, b); schedule();
    }).catch(() => L.decoding.delete(k));
  }

  function schedule() {
    const m = L.media;
    if (!m || !L.ac) return;
    const t0 = m.currentTime, cur = Math.floor(t0 / L.P);
    for (const k of [...L.bufs.keys()]) if (k < cur - 1 || k > cur + 3) L.bufs.delete(k); // bellek: yalnız yakın parçalar
    for (let k = cur; k <= cur + 2; k++) decode(k);
    if (m.paused || m.seeking || m.readyState < 3 || L.ac.state !== 'running') return;
    const now = L.ac.currentTime, lat = L.ac.outputLatency || L.ac.baseLatency || 0;
    for (let k = cur; k <= cur + 2; k++) {
      if (L.nodes.has(k) || !L.bufs.has(k)) continue;
      const b = L.bufs.get(k), when = now + (k * L.P - t0) / (m.playbackRate || 1) - lat, end = when + Math.min(L.P, b.duration);
      if (end <= now) continue;
      const src = L.ac.createBufferSource(); src.buffer = b; src.playbackRate.value = m.playbackRate || 1; src.connect(L.gain);
      if (when >= now) src.start(when); else src.start(now, (now - when) * (m.playbackRate || 1));
      src.stop(end);
      L.nodes.set(k, { src, when });
      src.onended = () => { if (L.nodes.get(k) && L.nodes.get(k).src === src) L.nodes.delete(k); };
    }
  }
  function drift() { // görüntüyle ses arasındaki kaymayı ölç; 0,12 sn'yi geçerse yeniden eşle
    const m = L.media; if (!m || m.paused || !L.ac) return;
    const k = Math.floor(m.currentTime / L.P), n = L.nodes.get(k);
    if (!n) return;
    const lat = L.ac.outputLatency || L.ac.baseLatency || 0;
    // şu an duyulan örnek, gecikme kadar önce çalınmaya başlanmış olandır
    const heard = k * L.P + (L.ac.currentTime - lat - n.when) * (m.playbackRate || 1);
    L.lastDrift = heard - m.currentTime;
    if (Math.abs(L.lastDrift) > 0.12) { L.resyncs = (L.resyncs || 0) + 1; stopAll(); schedule(); }
  }
  function volume() {
    if (!L.gain) return;
    L.gain.gain.value = L.ownAudio ? 1 : (L.media.muted ? 0 : L.media.volume);
  }

  function makePlayer(j) {
    const isVideo = file ? file.type.startsWith('video') : true;
    const m = document.createElement(isVideo ? 'video' : 'audio');
    m.controls = true; m.playsInline = true; m.preload = 'auto';
    // Dosyada kendi sesi var (orijinal, müzikli): hep sessiz tutulur, ses düzeyi bizim düğümümüzde
    L.ownAudio = !!file;
    m.muted = L.ownAudio;
    m.src = file ? URL.createObjectURL(file) : `/api/jobs/${j.id}/source${kq()}`;
    $('player').innerHTML = ''; $('player').appendChild(m);
    L.media = m; L.startedAt = Date.now();
    const resync = () => { stopAll(); schedule(); };
    m.addEventListener('play', () => { ensureAC(); resync(); });
    m.addEventListener('playing', resync);
    m.addEventListener('pause', stopAll);
    m.addEventListener('waiting', stopAll);
    m.addEventListener('seeking', stopAll);
    m.addEventListener('seeked', resync);
    m.addEventListener('ratechange', resync);
    m.addEventListener('ended', stopAll);
    m.addEventListener('volumechange', () => { if (L.ownAudio && !m.muted) m.muted = true; volume(); });
    m.addEventListener('canplay', () => { if (!m.dataset.auto) { m.dataset.auto = '1'; m.play().catch(() => { m.muted = true; L.ownAudio = true; volume(); m.play().catch(() => {}); }); } }, { once: false });
    volume();
    L.timer = setInterval(() => {
      schedule(); drift(); fetchPieces();
      const tm = m.currentTime;
      if (!L.done && !m.paused && tm + 0.5 > readySec()) { L.stalled = true; m.pause(); $('stage').textContent = t('st_stalled'); }
      if (L.stalled && (L.done || readySec() > tm + 8)) { L.stalled = false; m.play().catch(() => {}); }
    }, 250);
    $('stats').textContent = t('watch_at', { w: Math.round((Date.now() - t0) / 1000) });
  }

  // ------------------------------------------------------------------ iş takibi
  let job = null, poll = null, tick = null, t0 = 0;
  const setBar = (p) => { $('bar').style.width = `${Math.round(Math.max(0, Math.min(1, p)) * 100)}%`; };
  const W = { queued: 0.02, models: 0.02, info: 0.05, download: 0.1, separate: 0.12, mux: 0.97, done: 1 };

  function fail(code) {
    clearInterval(poll); clearInterval(tick); $('cancel').hidden = true; $('start').disabled = false;
    $('stage').innerHTML = ''; const e = document.createElement('span'); e.className = 'err';
    e.textContent = t('e_' + code) === 'e_' + code ? t('e_internal') : t('e_' + code); $('stage').appendChild(e);
    if (code === 'password') { key = ''; localStorage.removeItem('kalam_key'); $('pwCard').hidden = false; }
  }

  function show(j) {
    job = j;
    if (j.title) $('title').textContent = j.title;
    if (j.status === 'error') return fail(j.error);
    L.job = j.id; L.P = j.piece_seconds || 20; L.pieces = j.pieces || 0; L.done = j.status === 'done';
    fetchPieces();
    if (!L.media && L.pieces > 0 && (file || j.video_live)) makePlayer(j);
    setBar(j.stage === 'separate' ? 0.12 + 0.85 * j.progress : (W[j.stage] || 0));
    if (!L.stalled) {
      if (L.media && j.status !== 'done') $('stage').textContent = t('st_watch', { p: Math.round(j.progress * 100) });
      else $('stage').textContent = t('st_' + j.stage, { p: Math.round(j.progress * 100) });
    }
    if (j.status === 'done') {
      clearInterval(poll); clearInterval(tick);
      $('cancel').hidden = true; $('start').disabled = false; $('timer').textContent = '';
      const base = `/api/jobs/${j.id}/`, d = key ? '&dl=1' : '?dl=1';
      if (!L.media) { // görüntü canlı gelemediyse: bitmiş dosya
        const v = document.createElement(j.has_video ? 'video' : 'audio');
        v.controls = true; v.playsInline = true; v.src = base + 'kalam.mp4' + kq();
        $('player').innerHTML = ''; $('player').appendChild(v); v.play().catch(() => {});
      }
      $('dlVideo').href = base + 'kalam.mp4' + kq() + d; $('dlVideo').hidden = false;
      $('dlAudio').href = base + 'kalam.opus' + kq() + d; $('dlAudio').hidden = false;
      const tm = j.timings || {};
      $('stats').textContent = (L.startedAt ? t('watch_at', { w: Math.round((L.startedAt - t0) / 1000) }) : '') +
        t('stats', { d: dur(j.duration), t: Math.round((Date.now() - t0) / 1000) }) + ' — ' +
        t('timings', { info: tm.info ?? 0, download: tm.download ?? 0, separate: tm.separate ?? 0, mux: tm.mux ?? 0 });
    }
  }

  function startPolling() {
    clearInterval(poll); clearInterval(tick);
    tick = setInterval(() => { $('timer').textContent = `${Math.floor((Date.now() - t0) / 1000)} ${t('sec')}`; }, 250);
    poll = setInterval(async () => {
      try { const r = await api(`/api/jobs/${job.id}`); if (r.status === 401) return fail('password'); show(await r.json()); } catch (e) { /* ağ kesintisi */ }
    }, 700);
  }

  $('start').onclick = async () => {
    const url = $('url').value.trim(), mode = document.querySelector('input[name=mode]:checked').value;
    if (!url && !file) { $('url').focus(); return; }
    ensureAC(); // dokunuşla açılan ses bağlamı: video sonra kendiliğinden sesli başlayabilsin
    resetLive();
    $('work').hidden = false; $('player').innerHTML = ''; $('title').textContent = ''; $('stats').textContent = '';
    $('dlVideo').hidden = true; $('dlAudio').hidden = true; $('cancel').hidden = false; $('start').disabled = true;
    t0 = Date.now(); setBar(0); $('stage').textContent = t('st_queued');
    $('work').scrollIntoView({ behavior: 'smooth' });
    let r;
    try {
      if (file) {
        r = await new Promise((res, rej) => {
          const x = new XMLHttpRequest();
          x.open('PUT', `/api/upload?mode=${mode}&name=${encodeURIComponent(file.name)}`);
          x.setRequestHeader('X-Kalam-Key', key);
          x.upload.onprogress = (e) => { if (e.lengthComputable) { setBar(0.1 * e.loaded / e.total); $('stage').textContent = t('st_upload', { p: Math.round(100 * e.loaded / e.total) }); } };
          x.onload = () => res({ status: x.status, json: async () => JSON.parse(x.responseText) });
          x.onerror = rej; x.send(file);
        });
      } else {
        r = await api('/api/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url, mode }) });
      }
    } catch (e) { return fail('internal'); }
    if (r.status === 401) return fail('password');
    const j = await r.json();
    if (j.error && !j.id) return fail(j.error);
    show(j); if (j.status !== 'done') startPolling();
  };
  $('cancel').onclick = () => { if (job) api(`/api/jobs/${job.id}/cancel`, { method: 'POST' }); };
})();
