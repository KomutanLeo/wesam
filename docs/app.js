// Kalam web: dosyayı tarayıcıda çözer, işçide temizletir, hazır olan kısmı videoyla eş zamanlı çalar.
(() => {
  'use strict';
  const SR = 44100, START = 4;
  const $ = (id) => document.getElementById(id);
  const I = window.KALAM_I18N;
  let lang = localStorage.getItem('kalam_lang');
  const t = (k, a = {}) => { let s = (I[lang] && I[lang][k]) || I.tr[k] || k; for (const [x, v] of Object.entries(a)) s = s.replace(`{${x}}`, v); return s; };
  const dur = (s) => { s = Math.max(0, Math.round(s)); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60;
    return h ? `${h} ${t('hour')} ${m} ${t('min')}` : m ? `${m} ${t('min')} ${x} ${t('sec')}` : `${x} ${t('sec')}`; };

  function applyLang() {
    document.documentElement.lang = lang; document.documentElement.dir = I[lang].dir;
    document.querySelectorAll('[data-t]').forEach((e) => { e.textContent = t(e.dataset.t); });
    $('langBtn').textContent = t('lang'); $('langBtn').hidden = false;
    $('langView').hidden = true; $('mainView').hidden = false;
  }
  document.querySelectorAll('[data-lang]').forEach((b) => b.onclick = () => { lang = b.dataset.lang; localStorage.setItem('kalam_lang', lang); applyLang(); });
  $('langBtn').onclick = () => { $('mainView').hidden = true; $('langView').hidden = false; };
  if (lang && I[lang]) applyLang(); else $('langView').hidden = false;

  // ------------------------------------------------------------ durum
  // GPU yoksa tarayıcıda Temiz mod yavaştır: Hızlı varsayılan olur
  (async () => {
    const ad = navigator.gpu && await navigator.gpu.requestAdapter().catch(() => null);
    if (!ad || ad.isFallbackAdapter || (ad.info && ad.info.isFallbackAdapter)) { document.querySelector('input[name=quality][value=fast]').checked = true; $('gpuNote').textContent = t('no_gpu'); }
  })();
  let file = null, media = null, worker = null, ac = null, node = null;
  let n = 0, cleanL = null, cleanR = null, ready = 0, done = false, running = false, firstAt = 0, useClean = true, playPos = 0, stalled = false, mp3Url = null;

  $('file').onchange = () => {
    file = $('file').files[0] || null;
    $('fileName').textContent = file ? `${file.name} · ${(file.size / 1048576).toFixed(1)} MB` : '';
    $('start').disabled = !file;
  };

  const setStage = (s) => { $('stage').textContent = s; };
  const setBar = (p) => { $('bar').style.width = `${Math.round(Math.min(1, Math.max(0, p)) * 100)}%`; };

  // Takılmadan izleme için ne kadar beklenmeli (Android'deki LiveSession.waitSeconds)
  function waitSeconds() {
    const r = ready / SR; if (r < START || !firstAt) return null;
    const el = (performance.now() - firstAt) / 1000; if (el < 1) return null;
    const s = r / el; if (done || s >= 1.1) return 0;
    const need = (n / SR - r) * (1 - s) / s * 1.15;
    return r >= need ? 0 : (need - r) / (1 - s);
  }

  function ensureAudio() {
    if (ac) return;
    ac = new AudioContext({ sampleRate: SR });
    node = ac.createScriptProcessor(4096, 0, 2);
    node.onaudioprocess = (e) => {
      const L = e.outputBuffer.getChannelData(0), R = e.outputBuffer.getChannelData(1), N = L.length;
      if (!useClean || !media || media.paused || media.seeking || !cleanL) { L.fill(0); R.fill(0); return; }
      const lat = (ac.outputLatency || 0) + (ac.baseLatency || 0) + N / SR;
      const target = Math.round((media.currentTime + lat) * SR);
      if (Math.abs(target - playPos) > 0.25 * SR) playPos = target; // görüntüyle eşle
      for (let i = 0; i < N; i++) { const p = playPos + i; if (p >= 0 && p < ready) { L[i] = cleanL[p] / 32768; R[i] = cleanR[p] / 32768; } else { L[i] = 0; R[i] = 0; } }
      playPos += N;
    };
    node.connect(ac.destination);
  }

  function setClean(on) {
    useClean = on; $('tClean').classList.toggle('on', on); $('tOrig').classList.toggle('on', !on);
    if (media) media.muted = on;
    playPos = -1e9;
  }
  $('tClean').onclick = () => setClean(true);
  $('tOrig').onclick = () => setClean(false);

  function makePlayer() {
    $('player').innerHTML = '';
    media = document.createElement(file.type.startsWith('video') ? 'video' : 'audio');
    media.src = URL.createObjectURL(file); media.controls = true; media.playsInline = true; media.muted = true; media.preload = 'auto';
    media.addEventListener('play', () => { ensureAudio(); ac.resume(); });
    media.addEventListener('seeking', () => { playPos = -1e9; });
    $('player').appendChild(media);
  }

  // Oynatma konumu hazır olanı geçerse bekle, yetişince sürdür
  setInterval(() => {
    if (!media || !running && !done) return;
    const w = waitSeconds();
    if (!media.dataset.started) {
      if (w === 0) { media.dataset.started = '1'; $('toggle').hidden = false; media.play().catch(() => {}); }
      else if (w > 0) $('eta').textContent = t('waiting', { t: dur(w) });
      return;
    }
    if (!useClean || done) { if (stalled && done) { stalled = false; media.play().catch(() => {}); } return; }
    const pos = media.currentTime * SR;
    if (!stalled && !media.paused && pos + SR > ready) { stalled = true; media.pause(); setStage(t('stalled')); }
    else if (stalled && ready > pos + 3 * SR) { stalled = false; setStage(t('separating')); media.play().catch(() => {}); }
  }, 250);

  async function decode(f) {
    const ctx = new OfflineAudioContext(2, 1, SR);
    const ab = await ctx.decodeAudioData(await f.arrayBuffer());
    const L = new Float32Array(ab.length); L.set(ab.getChannelData(0));
    const R = new Float32Array(ab.length); R.set(ab.numberOfChannels > 1 ? ab.getChannelData(1) : ab.getChannelData(0));
    return [L, R];
  }

  function onWorker(e) {
    const m = e.data;
    if (m.type === 'models') { setStage(t('models', { p: Math.round(m.p * 100) })); setBar(m.p); }
    else if (m.type === 'engine') { window.__kalamEngine = m; }
    else if (m.type === 'stage') { setStage(t(m.stage)); if (m.stage === 'separating') setBar(0); }
    else if (m.type === 'audio') {
      if (!firstAt) firstAt = performance.now();
      cleanL.set(m.l, m.pos); cleanR.set(m.r, m.pos); ready = m.pos + m.l.length;
      const p = ready / n; setBar(p);
      if (media.dataset.started) $('eta').textContent = p < 1 && m.sec > 0 ? t('eta', { t: dur(m.sec * (1 - p) / p) }) + ' · ' + t('live') : '';
      else if (waitSeconds() == null) $('eta').textContent = t('eta_calc');
    } else if (m.type === 'done') {
      running = false; done = true; setBar(1); setStage(t('done')); $('eta').textContent = '';
      $('stats').textContent = t('stats', { d: dur(n / SR), t: dur(m.sec), x: (n / SR / m.sec).toFixed(1), e: m.engine });
      $('cancel').hidden = true; $('mp3').hidden = false; $('start').disabled = false;
      window.__kalam = { n, cleanL, cleanR, sec: m.sec, engine: m.engine };
    } else if (m.type === 'error') {
      running = false; $('start').disabled = false; $('cancel').hidden = true;
      setStage(m.message === 'cancelled' ? t('cancelled') : t('err_generic', { m: m.message }));
    }
  }

  $('start').onclick = async () => {
    if (!file) return;
    ensureAudio(); ac.resume();
    if (mp3Url) { URL.revokeObjectURL(mp3Url); mp3Url = null; }
    $('work').hidden = false; $('toggle').hidden = true; $('mp3').hidden = true; $('mp3Link').hidden = true; $('cancel').hidden = false; $('stats').textContent = ''; $('eta').textContent = '';
    window.__kalam = null; $('start').disabled = true; done = false; running = true; ready = 0; firstAt = 0; stalled = false; setClean(true); setBar(0);
    setStage(t('decoding')); makePlayer();
    let L, R;
    try { [L, R] = await decode(file); } catch (err) { running = false; $('start').disabled = false; setStage(t('err_decode')); return; }
    n = L.length; cleanL = new Int16Array(n); cleanR = new Int16Array(n);
    if (!worker) { worker = new Worker('worker.js'); worker.onmessage = onWorker; worker.onerror = (e) => onWorker({ data: { type: 'error', message: e.message } }); }
    const mode = document.querySelector('input[name=mode]:checked').value;
    const quality = document.querySelector('input[name=quality]:checked').value;
    worker.postMessage({ cmd: 'run', left: L, right: R, mode, quality }, [L.buffer, R.buffer]);
    $('work').scrollIntoView({ behavior: 'smooth' });
  };
  $('cancel').onclick = () => { if (worker && running) worker.postMessage({ cmd: 'cancel' }); };

  $('mp3').onclick = () => {
    $('mp3').disabled = true;
    const w = new Worker('mp3worker.js');
    w.onmessage = (e) => {
      if (e.data.p !== undefined) { $('mp3').textContent = t('mp3_making', { p: Math.round(e.data.p * 100) }); return; }
      mp3Url = URL.createObjectURL(e.data.blob); w.terminate();
      const a = $('mp3Link'); a.href = mp3Url; a.download = file.name.replace(/\.[^.]+$/, '') + ' (müziksiz).mp3'; a.textContent = t('mp3_ready');
      a.hidden = false; $('mp3').hidden = true; $('mp3').disabled = false; $('mp3').textContent = t('mp3'); a.click();
    };
    w.postMessage({ l: cleanL, r: cleanR });
  };
})();
