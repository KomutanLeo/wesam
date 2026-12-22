// Arka plan işçisi: modelleri yükler, sesi parça parça temizler, hazır olanı ana sayfaya yollar.
importScripts('vendor/ort.min.js', 'dsp.js');
const D = self.KalamDSP;
ort.env.wasm.wasmPaths = new URL('vendor/', self.location).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min((self.navigator.hardwareConcurrency || 4) - 1, 8)) : 1;
ort.env.logLevel = 'error';

const MODELS = [
  { key: 'mdx', url: 'models/mdx9482.onnx', size: 29704436 },
  { key: 'sv', url: 'models/spleeter_vocals.onnx', size: 39318336 },
  { key: 'sa', url: 'models/spleeter_accompaniment.onnx', size: 39318343 },
  { key: 'vad', url: 'models/silero_vad.onnx', size: 2204103 },
];
const CACHE = 'kalam-models-v1';
let sessions = {}, ep = null, engine = '', gpuNote = '', cancelled = false;
const post = (m, t) => self.postMessage(m, t || []);

async function fetchModels(keys) {
  const cache = await caches.open(CACHE).catch(() => null);
  const list = MODELS.filter((m) => keys.includes(m.key));
  const total = list.reduce((a, m) => a + m.size, 0);
  let done = 0; const out = {};
  for (const m of list) {
    const url = new URL(m.url, self.location).href;
    let res = cache && await cache.match(url);
    if (res) { out[m.key] = await res.arrayBuffer(); done += m.size; post({ type: 'models', p: done / total }); continue; }
    res = await fetch(url);
    if (!res.ok) throw new Error(`model indirilemedi (${res.status})`);
    const reader = res.body.getReader(), parts = []; let got = 0;
    for (;;) {
      const { done: end, value } = await reader.read();
      if (end) break;
      parts.push(value); got += value.length;
      post({ type: 'models', p: (done + got) / total });
    }
    const blob = new Blob(parts);
    if (cache) await cache.put(url, new Response(blob)).catch(() => {});
    out[m.key] = await blob.arrayBuffer(); done += m.size;
  }
  return out;
}

const snr = (r, e) => { let s = 0, d = 0; for (let i = 0; i < r.length; i++) { s += r[i] * r[i]; d += (r[i] - e[i]) ** 2; } return 10 * Math.log10((s + 1e-20) / (d + 1e-20)); };

/** GPU varsa dener; sonucu işlemciyle karşılaştırır (bozuk sürücü sessizce yanlış ses üretmesin). */
async function pickEp(buf) {
  if (ep) return ep;
  ep = 'wasm';
  if (self.navigator.gpu) {
    try {
      const opt = (e) => ({ executionProviders: [e], graphOptimizationLevel: 'all' });
      const x = new Float32Array(2 * 512 * 1024); for (let i = 0; i < x.length; i++) x[i] = (((i * 2654435761) >>> 9) % 1000) / 1000 * 60 / (1 + (i % 1024) / 40);
      const run = async (s) => (await s.run({ x: new ort.Tensor('float32', x.slice(), [2, 1, 512, 1024]) })).y.data;
      const c = await ort.InferenceSession.create(buf, opt('wasm')), g = await ort.InferenceSession.create(buf, opt('webgpu'));
      await run(c); await run(g); // ısınma (GPU gölgelendiricileri derlenir)
      let t = performance.now(); const a = await run(c); const tc = performance.now() - t;
      t = performance.now(); const b = await run(g); const tg = performance.now() - t;
      const q = snr(a, b);
      gpuNote = `GPU uyumu ${q.toFixed(0)} dB · GPU ${tg.toFixed(0)} ms / CPU ${tc.toFixed(0)} ms`;
      if (q > 40 && tg < tc * 0.8) ep = 'webgpu'; // yazılımla taklit edilen GPU (ekran kartı yok) yavaştır
      await c.release(); await g.release();
    } catch (e) { gpuNote = 'GPU: ' + String(e && e.message || e).slice(0, 120); }
  }
  post({ type: 'engine', ep, note: gpuNote });
  return ep;
}

async function load(keys) {
  const need = keys.filter((k) => !sessions[k]);
  if (!need.length) return;
  const buf = await fetchModels(need);
  post({ type: 'stage', stage: 'init' });
  if (buf.sv) await pickEp(buf.sv);
  for (const k of need) {
    sessions[k] = await ort.InferenceSession.create(buf[k], { executionProviders: [k === 'vad' ? 'wasm' : ep], graphOptimizationLevel: 'all' });
  }
  engine = ep === 'webgpu' ? 'GPU (WebGPU)' : `CPU · ${ort.env.wasm.numThreads}`;
}

async function process({ left, right, mode, quality }) {
  cancelled = false;
  const fast = quality === 'fast';
  await load(fast ? ['sv', 'sa', 'vad'] : ['mdx', 'sv', 'sa', 'vad']);
  const { mdx, sv, sa, vad } = sessions, n = left.length;
  const runMdx = async (x) => (await mdx.run({ [mdx.inputNames[0]]: new ort.Tensor('float32', x, [1, 4, 2048, 256]) }))[mdx.outputNames[0]].data;
  const runSpl = async (x) => { const t = new ort.Tensor('float32', x, [2, 1, 512, 1024]); return [(await sv.run({ x: t })).y.data, (await sa.run({ x: t })).y.data]; };
  let state = new Float32Array(256), ctx = new Float32Array(64);
  const prob = async (frame) => {
    const x = new Float32Array(576); x.set(ctx); x.set(frame, 64);
    const o = await vad.run({ input: new ort.Tensor('float32', x, [1, 576]), state: new ort.Tensor('float32', state, [2, 1, 128]), sr: new ort.Tensor('int64', BigInt64Array.from([16000n]), []) });
    state = o.stateN.data.slice(); ctx = x.slice(512); return o.output.data[0];
  };
  post({ type: 'stage', stage: 'separating', engine });
  const t0 = performance.now();
  const toI16 = (x) => { const y = new Int16Array(x.length); for (let i = 0; i < x.length; i++) y[i] = Math.round(x[i] * 32767); return y; };
  const gate = new D.StreamGate(mode === 'recitation' ? null : prob, async (l, r, pos) => {
    const a = toI16(l), b = toI16(r);
    post({ type: 'audio', pos, l: a, r: b, sec: (performance.now() - t0) / 1000 }, [a.buffer, b.buffer]);
  });
  let peak = 0; for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(left[i]), Math.abs(right[i]));
  const spl = new D.SpleeterSeparator(runSpl);
  const emit = (l, r) => { if (cancelled) throw new Error('iptal'); return gate.write(l, r); };
  if (!fast) {
    // Temiz: MDX çıktısı girdinin üstüne yazılır (ek bellek yok); Spleeter hazır olan kısmı hemen işler
    const sep = new D.MdxSeparator(runMdx);
    await sep.separate(left, right, n, left, right, peak > 0.9 ? 0.9 / peak : 1,
      async (k, upto) => { await spl.pump(left, right, upto, n, emit); }, () => cancelled);
  }
  await spl.pump(left, right, n, n, emit);
  await gate.finish();
  post({ type: 'done', sec: (performance.now() - t0) / 1000, engine });
}

self.onmessage = async (e) => {
  const m = e.data;
  if (m.cmd === 'cancel') { cancelled = true; return; }
  if (m.cmd === 'run') {
    try { await process(m); } catch (err) { post({ type: 'error', message: cancelled ? 'cancelled' : String(err && err.message || err) }); }
  }
};
