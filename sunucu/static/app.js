(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const I = window.KALAM_I18N;
  let lang = localStorage.getItem('kalam_lang');
  let key = localStorage.getItem('kalam_key') || '';
  const t = (k, a = {}) => { let s = (I[lang] && I[lang][k]) || I.tr[k] || k; for (const [x, v] of Object.entries(a)) s = s.split(`{${x}}`).join(v); return s; };
  const dur = (s) => { s = Math.round(s); const m = Math.floor(s / 60), x = s % 60; return m ? `${m} ${t('min')} ${x} ${t('sec')}` : `${x} ${t('sec')}`; };
  const api = (path, opt = {}) => fetch(path, { ...opt, headers: { ...(opt.headers || {}), 'X-Kalam-Key': key } });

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

  const q = new URLSearchParams(location.search).get('url') || new URLSearchParams(location.search).get('v');
  if (q) $('url').value = q;

  let ready = false;
  async function health() {
    try {
      const h = await (await fetch('/api/health')).json();
      ready = h.ready;
      $('pwCard').hidden = !(h.password && !key);
      $('server').textContent = h.ready ? t('server_ready', { g: (h.gpu || 'CPU') + (h.fp16 ? ' · fp16' : '') }) : t('server_loading');
      if (!h.ready) setTimeout(health, 3000);
    } catch (e) { $('server').textContent = t('server_down'); setTimeout(health, 5000); }
  }
  $('pwOk').onclick = () => { key = $('pw').value; localStorage.setItem('kalam_key', key); $('pwCard').hidden = true; };

  $('paste').onclick = async () => { try { $('url').value = (await navigator.clipboard.readText()).trim(); } catch (e) { $('url').focus(); } };
  let file = null;
  $('file').onchange = () => { file = $('file').files[0] || null; $('fileName').textContent = file ? `${file.name} · ${(file.size / 1048576).toFixed(1)} MB` : ''; if (file) $('url').value = ''; };
  $('url').oninput = () => { if ($('url').value) { file = null; $('file').value = ''; $('fileName').textContent = ''; } };

  let job = null, poll = null, tick = null, t0 = 0;
  const setBar = (p) => { $('bar').style.width = `${Math.round(Math.max(0, Math.min(1, p)) * 100)}%`; };
  const W = { queued: 0.02, models: 0.02, info: 0.05, download: 0.12, decode: 0.18, separate: 0.2, mux: 0.95, done: 1 };

  function fail(code) {
    clearInterval(poll); clearInterval(tick); $('cancel').hidden = true; $('start').disabled = false;
    $('stage').innerHTML = ''; const e = document.createElement('span'); e.className = 'err'; e.textContent = t('e_' + code) === 'e_' + code ? t('e_internal') : t('e_' + code); $('stage').appendChild(e);
    if (code === 'password') { key = ''; localStorage.removeItem('kalam_key'); $('pwCard').hidden = false; }
  }

  function show(j) {
    job = j;
    if (j.title) $('title').textContent = j.title;
    if (j.status === 'error') return fail(j.error);
    const p = j.stage === 'separate' ? 0.2 + 0.75 * j.progress : (W[j.stage] || 0);
    setBar(p);
    $('stage').textContent = t('st_' + j.stage, { p: Math.round(j.progress * 100) });
    if (j.status === 'done') {
      clearInterval(poll); clearInterval(tick);
      $('cancel').hidden = true; $('start').disabled = false;
      const k = key ? `?k=${encodeURIComponent(key)}` : '', d = key ? '&dl=1' : '?dl=1';
      const base = `/api/jobs/${j.id}/`;
      $('player').innerHTML = '';
      const v = document.createElement(j.has_video ? 'video' : 'audio');
      v.controls = true; v.playsInline = true; v.preload = 'auto'; v.src = base + 'kalam.mp4' + k;
      $('player').appendChild(v); v.play().catch(() => {});
      $('dlVideo').href = base + 'kalam.mp4' + k + d; $('dlVideo').hidden = false;
      $('dlAudio').href = base + 'kalam.opus' + k + d; $('dlAudio').hidden = false;
      $('timer').textContent = '';
      const tm = Object.fromEntries(Object.entries(j.timings).map(([a, b]) => [a, b]));
      $('stats').textContent = t('stats', { d: dur(j.duration), t: Math.round((Date.now() - t0) / 1000) }) + ' — ' +
        t('timings', { info: tm.info ?? 0, download: tm.download ?? 0, separate: tm.separate ?? 0, mux: tm.mux ?? 0 });
    }
  }

  function startPolling() {
    clearInterval(poll); clearInterval(tick);
    tick = setInterval(() => { $('timer').textContent = `${Math.floor((Date.now() - t0) / 1000)} ${t('sec')}`; }, 250);
    poll = setInterval(async () => {
      try { const r = await api(`/api/jobs/${job.id}`); if (r.status === 401) return fail('password'); show(await r.json()); } catch (e) { /* ağ kesintisi: sonraki denemede */ }
    }, 600);
  }

  $('start').onclick = async () => {
    const url = $('url').value.trim(), mode = document.querySelector('input[name=mode]:checked').value;
    if (!url && !file) { $('url').focus(); return; }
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
          x.upload.onprogress = (e) => { if (e.lengthComputable) { setBar(0.15 * e.loaded / e.total); $('stage').textContent = t('st_upload', { p: Math.round(100 * e.loaded / e.total) }); } };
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
