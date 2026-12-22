// dsp.js'in (sitenin işlem çekirdeği) Python referansıyla karşılaştırması.
// Kullanım: node tools/parity.mjs <fixtures_dizini> <mdx.onnx> <spleeter_dizini> <silero_vad.onnx>
// fixtures: web_mix.f32, web_mdx.f32, web_chain.f32 (Android deposundaki tools/ betikleriyle üretilir)
import { createRequire } from 'module';
import fs from 'fs';
const require = createRequire(import.meta.url);
const ort = require(process.env.ORT_NODE || 'onnxruntime-node');
const D = require('../docs/dsp.js');
const [fx, mdxPath, splDir, vadPath] = process.argv.slice(2);
const f32 = (p) => { const b = fs.readFileSync(p); return new Float32Array(b.buffer, b.byteOffset, b.length / 4); };
const snr = (r, e) => { let s = 0, d = 0; for (let i = 0; i < r.length; i++) { s += r[i] * r[i]; d += (r[i] - e[i]) ** 2; } return 10 * Math.log10((s + 1e-20) / (d + 1e-20)); };
const mix = f32(`${fx}/web_mix.f32`), n = mix.length / 2;
const L = mix.slice(0, n), R = mix.slice(n);
const opts = { intraOpNumThreads: 4, graphOptimizationLevel: 'all' };
const mdx = await ort.InferenceSession.create(mdxPath, opts);
const sv = await ort.InferenceSession.create(`${splDir}/vocals.onnx`, opts), sa = await ort.InferenceSession.create(`${splDir}/accompaniment.onnx`, opts);
const vad = await ort.InferenceSession.create(vadPath, { intraOpNumThreads: 1 });

const runMdx = async (x) => (await mdx.run({ [mdx.inputNames[0]]: new ort.Tensor('float32', x, [1, 4, 2048, 256]) }))[mdx.outputNames[0]].data;
const runSpl = async (x) => { const t = new ort.Tensor('float32', x, [2, 1, 512, 1024]); return [(await sv.run({ x: t })).y.data, (await sa.run({ x: t })).y.data]; };
let state = new Float32Array(256), ctx = new Float32Array(64);
const prob = async (frame) => {
  const x = new Float32Array(576); x.set(ctx); x.set(frame, 64);
  const o = await vad.run({ input: new ort.Tensor('float32', x, [1, 576]), state: new ort.Tensor('float32', state, [2, 1, 128]), sr: new ort.Tensor('int64', BigInt64Array.from([16000n]), []) });
  state = o.stateN.data.slice(); ctx = x.slice(512); return o.output.data[0];
};

let peak = 0; for (let i = 0; i < mix.length; i++) peak = Math.max(peak, Math.abs(mix[i]));
const t0 = Date.now();
const sep = new D.MdxSeparator(runMdx), spl = new D.SpleeterSeparator(runSpl);
const chainL = new Float32Array(n), chainR = new Float32Array(n), gatedL = new Float32Array(n);
const gate = new D.StreamGate(prob, async (l, r, pos) => gatedL.set(l, pos));
let avail = 0;
const emit = async (l, r, pos) => { chainL.set(l, pos); chainR.set(r, pos); await gate.write(l, r); };
// MDX çıktısı girdinin üstüne yazılır (bellek); Spleeter hazır olan kısmı hemen işler — tarayıcıdaki akışın aynısı
await sep.separate(L, R, n, L, R, peak > 0.9 ? 0.9 / peak : 1, (k, upto) => { avail = upto; });
const mdxRef = f32(`${fx}/web_mdx.f32`);
console.log('MDX ↔ Python: SNR %s dB', snr(mdxRef.subarray(0, n), L).toFixed(1));
await spl.pump(L, R, n, n, emit);
await gate.finish();
const ref = f32(`${fx}/web_chain.f32`);
console.log('MDX → Spleeter ↔ Python: SNR %s dB (sol), %s dB (sağ)', snr(ref.subarray(0, n), chainL).toFixed(1), snr(ref.subarray(n), chainR).toFixed(1));
let on = 0; for (let i = 0; i < n; i++) if (gatedL[i] !== 0) on++;
if (process.env.GATED_OUT) fs.writeFileSync(process.env.GATED_OUT, Buffer.from(gatedL.buffer));
console.log('kapı açık: %%%s; süre %s sn (%s sn ses)', (100 * on / n).toFixed(1), ((Date.now() - t0) / 1000).toFixed(1), (n / 44100).toFixed(1));
