/*
 * Kalam ses işleme çekirdeği (tarayıcı ve Node). Android uygulamasındaki Kotlin çekirdeğinin birebir karşılığıdır:
 *   MDX-Net (UVR_MDXNET_9482) → Spleeter 2stems (kalan müzik izi) → Silero VAD kapısı.
 * Python referansıyla karşılaştırması: tools/parity.mjs.
 */
(function (root) {
  'use strict';
  const SR = 44100;

  // ---------------------------------------------------------------- FFT: boyut 2^k ya da 3·2^k, karmaşık, yerinde
  class FFT {
    constructor(n) {
      this.n = n;
      this.r3 = n % 3 === 0;
      const m = this.r3 ? n / 3 : n;
      if (m & (m - 1)) throw new Error('FFT boyutu 2^k ya da 3·2^k olmalı');
      this.m = m;
      const bits = Math.round(Math.log2(m));
      this.rev = new Uint32Array(m);
      for (let i = 0; i < m; i++) { let x = i, y = 0; for (let b = 0; b < bits; b++) { y = (y << 1) | (x & 1); x >>= 1; } this.rev[i] = y; }
      this.wc = new Float64Array(m / 2); this.ws = new Float64Array(m / 2);
      for (let i = 0; i < m / 2; i++) { this.wc[i] = Math.cos(2 * Math.PI * i / m); this.ws[i] = -Math.sin(2 * Math.PI * i / m); }
      if (this.r3) {
        this.tc = new Float64Array(n); this.ts = new Float64Array(n);
        for (let k = 0; k < n; k++) { this.tc[k] = Math.cos(2 * Math.PI * k / n); this.ts[k] = -Math.sin(2 * Math.PI * k / n); }
        this.br = [0, 1, 2].map(() => new Float64Array(m)); this.bi = [0, 1, 2].map(() => new Float64Array(m));
      }
    }
    _fft2(re, im) {
      const m = this.m, rev = this.rev, wc = this.wc, ws = this.ws;
      for (let i = 0; i < m; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
      for (let size = 2; size <= m; size <<= 1) {
        const half = size >> 1, step = m / size;
        for (let i = 0; i < m; i += size) {
          for (let j = 0, k = 0; j < half; j++, k += step) {
            const a = i + j, b = a + half, wr = wc[k], wi = ws[k];
            const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
            re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
          }
        }
      }
    }
    forward(re, im) { // e^{-iωt}, ölçeksiz
      if (!this.r3) return this._fft2(re, im);
      const m = this.m, n = this.n, br = this.br, bi = this.bi;
      for (let r = 0; r < 3; r++) { for (let q = 0; q < m; q++) { br[r][q] = re[3 * q + r]; bi[r][q] = im[3 * q + r]; } this._fft2(br[r], bi[r]); }
      for (let k = 0; k < n; k++) {
        const q = k % m; let sr = br[0][q], si = bi[0][q];
        for (let r = 1; r < 3; r++) {
          const t = (r * k) % n, wr = this.tc[t], wi = this.ts[t], xr = br[r][q], xi = bi[r][q];
          sr += xr * wr - xi * wi; si += xr * wi + xi * wr;
        }
        re[k] = sr; im[k] = si;
      }
    }
    inverse(re, im) { // 1/n ölçekli
      const n = this.n;
      for (let i = 0; i < n; i++) im[i] = -im[i];
      this.forward(re, im);
      const s = 1 / n;
      for (let i = 0; i < n; i++) { re[i] *= s; im[i] = -im[i] * s; }
    }
  }

  const hann = (n) => { const w = new Float64Array(n); for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n); return w; };

  // ---------------------------------------------------------------- MDX-Net STFT (torch.stft center=True reflect ile aynı)
  class MdxStft {
    constructor(nFft, hop, dimF, dimT) {
      Object.assign(this, { nFft, hop, dimF, dimT, chunk: hop * (dimT - 1) });
      this.fft = new FFT(nFft); this.w = hann(nFft);
      this.re = new Float64Array(nFft); this.im = new Float64Array(nFft);
      this.pl = new Float64Array(this.chunk + nFft); this.pr = new Float64Array(this.chunk + nFft);
      const len = nFft + hop * (dimT - 1), ws = new Float64Array(len);
      for (let t = 0; t < dimT; t++) for (let i = 0; i < nFft; i++) ws[t * hop + i] += this.w[i] * this.w[i];
      this.invNorm = new Float64Array(this.chunk);
      for (let i = 0; i < this.chunk; i++) this.invNorm[i] = 1 / Math.max(ws[nFft / 2 + i], 1e-11);
      this.al = new Float64Array(len); this.ar = new Float64Array(len);
    }
    forward(L, R, out) { // L/R: chunk; out: Float32Array(4·F·T)
      const { nFft: n, hop, dimF: F, dimT: T, chunk, w, re, im, pl, pr } = this, h = n / 2, P = F * T;
      for (const [x, p] of [[L, pl], [R, pr]]) {
        for (let i = 0; i < h; i++) p[i] = x[h - i];
        for (let i = 0; i < chunk; i++) p[h + i] = x[i];
        for (let j = 0; j < h; j++) p[h + chunk + j] = x[chunk - 2 - j];
      }
      for (let t = 0; t < T; t++) {
        const o = t * hop;
        for (let i = 0; i < n; i++) { re[i] = pl[o + i] * w[i]; im[i] = pr[o + i] * w[i]; }
        this.fft.forward(re, im);
        for (let k = 0; k < F; k++) {
          const nk = (n - k) % n, zr = re[k], zi = im[k], cr = re[nk], ci = -im[nk];
          out[k * T + t] = (zr + cr) / 2; out[P + k * T + t] = (zi + ci) / 2;
          out[2 * P + k * T + t] = (zi - ci) / 2; out[3 * P + k * T + t] = -(zr - cr) / 2;
        }
      }
    }
    inverse(spec, L, R) {
      const { nFft: n, hop, dimF: F, dimT: T, chunk, w, re, im, al, ar } = this, h = n / 2, P = F * T;
      al.fill(0); ar.fill(0);
      for (let t = 0; t < T; t++) {
        re.fill(0); im.fill(0);
        for (let k = 0; k < F; k++) {
          const lr = spec[k * T + t], li = k === 0 ? 0 : spec[P + k * T + t];
          const rr = spec[2 * P + k * T + t], ri = k === 0 ? 0 : spec[3 * P + k * T + t];
          re[k] = lr - ri; im[k] = li + rr;
          if (k > 0) { re[n - k] = lr + ri; im[n - k] = -li + rr; }
        }
        this.fft.inverse(re, im);
        const o = t * hop;
        for (let i = 0; i < n; i++) { al[o + i] += re[i] * w[i]; ar[o + i] += im[i] * w[i]; }
      }
      for (let i = 0; i < chunk; i++) { L[i] = al[h + i] * this.invNorm[i]; R[i] = ar[h + i] * this.invNorm[i]; }
    }
  }

  // ---------------------------------------------------------------- MDX-Net parça parça ayırma (MdxSeparator.kt)
  class MdxSeparator {
    /** run(Float32Array) → Promise<Float32Array>; çıktı girdinin üstüne yazılabilir (okunan bölge yazılandan hep ilerdedir). */
    constructor(run, p = { nFft: 6144, hop: 1024, dimF: 2048, dimT: 256, overlap: 0.1 }) {
      this.run = run; this.p = p;
      this.stft = new MdxStft(p.nFft, p.hop, p.dimF, p.dimT);
      this.chunk = this.stft.chunk; this.trim = p.nFft / 2;
      this.ov = Math.floor(p.overlap * this.chunk); this.step = this.chunk - this.ov;
      this.win = new Float32Array(this.chunk).fill(1);
      for (let i = 0; i < this.ov; i++) { const r = 0.5 - 0.5 * Math.cos(Math.PI * (i + 0.5) / this.ov); this.win[i] = r; this.win[this.chunk - 1 - i] = r; }
    }
    padded(n) { const gen = this.chunk - 2 * this.trim; return this.trim + n + (gen + this.trim - (n % gen)); }
    chunkCount(n) { return Math.ceil(this.padded(n) / this.step); }

    /** onChunk(k, yazılanSon) her parçadan sonra; out tam uzunlukta */
    async separate(inL, inR, n, outL, outR, scale = 1, onChunk = () => {}, cancelled = () => false) {
      const { chunk, trim, step, ov, win } = this, padded = this.padded(n), total = this.chunkCount(n);
      const xl = new Float32Array(chunk), xr = new Float32Array(chunk), yl = new Float32Array(chunk), yr = new Float32Array(chunk);
      const accL = new Float64Array(chunk), accR = new Float64Array(chunk), div = new Float64Array(chunk);
      const spec = new Float32Array(4 * this.p.dimF * this.p.dimT), plane = this.p.dimF * this.p.dimT;
      for (let k = 0; k < total; k++) {
        if (cancelled()) throw new Error('iptal');
        const start = k * step, end = Math.min(start + chunk, padded), len = end - start;
        for (let i = 0; i < chunk; i++) {
          const g = start - trim + i;
          if (i >= len || g < 0 || g >= n) { xl[i] = 0; xr[i] = 0; } else { xl[i] = inL[g] * scale; xr[i] = inR[g] * scale; }
        }
        this.stft.forward(xl, xr, spec);
        for (let c = 0; c < 4; c++) spec.fill(0, c * plane, c * plane + 3 * this.p.dimT);
        const pred = await this.run(spec);
        this.stft.inverse(pred, yl, yr);
        for (let i = 0; i < len; i++) {
          const w = k === 0 && i < ov ? 1 : win[i];
          accL[i] += yl[i] * w; accR[i] += yr[i] * w; div[i] += w;
        }
        const count = start + step >= padded ? len : step;
        let last = -1;
        for (let j = 0; j < count; j++) {
          const g = start + j - trim;
          if (g < 0 || g >= n) continue;
          const d = Math.max(div[j], 1e-8);
          outL[g] = accL[j] / d / scale; outR[g] = accR[j] / d / scale; last = g;
        }
        accL.copyWithin(0, count); accL.fill(0, chunk - count); accR.copyWithin(0, count); accR.fill(0, chunk - count);
        div.copyWithin(0, count); div.fill(0, chunk - count);
        await onChunk(k, last + 1, total);
      }
    }
  }

  // ---------------------------------------------------------------- Spleeter: örtüşen pencereler, Wiener maske (SpleeterSeparator.kt)
  const SPL = { N: 4096, HOP: 1024, FRAMES: 512, HALF: 256, BINS: 1024 };
  class SpleeterSeparator {
    /** run(Float32Array[2·512·1024]) → Promise<[v, a]> */
    constructor(run) {
      this.run = run; const { N, HALF, BINS, FRAMES, HOP } = SPL;
      this.fft = new FFT(N); this.w = hann(N);
      this.re = new Float64Array(N); this.im = new Float64Array(N);
      this.span = (HALF - 1) * HOP + N;
      this.spec = [0, 1].map(() => [new Float32Array(HALF * BINS * 2), new Float32Array(HALF * BINS * 2)]);
      this.mag = [0, 1].map(() => [new Float32Array(HALF * BINS), new Float32Array(HALF * BINS)]);
      this.vAcc = [0, 1].map(() => [new Float32Array(HALF * BINS), new Float32Array(HALF * BINS)]);
      this.aAcc = [0, 1].map(() => [new Float32Array(HALF * BINS), new Float32Array(HALF * BINS)]);
      this.modelIn = new Float32Array(2 * FRAMES * BINS);
      this.ramp = new Float32Array(HALF); for (let u = 0; u < HALF; u++) this.ramp[u] = (u + 0.5) / HALF;
      this.outLen = HALF * HOP + N;
      this.acc = [new Float64Array(this.outLen), new Float64Array(this.outLen)]; this.norm = new Float64Array(this.outLen);
      this.b = 0; this.outStart = -N / 2; this.emitted = 0;
    }
    /** Blok b için gereken kaynak sonu (örnek) */
    need() { return this.b * SPL.HALF * SPL.HOP - SPL.N / 2 + this.span; }

    /** Kaynak [0, avail) hazırken yapılabilecek blokları işler; kesinleşen çıktı emit(l, r, pos) ile verilir. n: toplam uzunluk. */
    async pump(srcL, srcR, avail, n, emit) {
      const { N, HOP, HALF, BINS, FRAMES } = SPL;
      while (this.emitted < n && (avail >= Math.min(this.need(), n))) {
        const b = this.b, cur = b % 2, prev = 1 - cur, start = b * HALF * HOP - N / 2;
        this._stftBlock(srcL, srcR, start, n, this.spec[cur], this.mag[cur]);
        for (let c = 0; c < 2; c++) {
          this.modelIn.set(this.mag[prev][c], c * FRAMES * BINS);
          this.modelIn.set(this.mag[cur][c], c * FRAMES * BINS + HALF * BINS);
        }
        const [v, a] = await this.run(this.modelIn);
        for (let c = 0; c < 2; c++) {
          const base = c * FRAMES * BINS, vp = this.vAcc[prev][c], ap = this.aAcc[prev][c], vc = this.vAcc[cur][c], ac = this.aAcc[cur][c];
          for (let u = 0; u < HALF; u++) {
            const w = this.ramp[u], o = u * BINS, i1 = base + o, i2 = base + HALF * BINS + o;
            for (let k = 0; k < BINS; k++) { vp[o + k] += w * v[i1 + k]; ap[o + k] += w * a[i1 + k]; vc[o + k] = (1 - w) * v[i2 + k]; ac[o + k] = (1 - w) * a[i2 + k]; }
          }
        }
        if (b >= 1) {
          const t0 = (b - 1) * HALF, off = t0 * HOP - N / 2 - this.outStart;
          this._istftBlock(this.spec[prev], this.vAcc[prev], this.aAcc[prev], off);
          for (let u = 0; u < HALF; u++) { const o = off + u * HOP; for (let i = 0; i < N; i++) this.norm[o + i] += this.w[i] * this.w[i]; }
          const final = b * HALF * HOP - N / 2, upto = Math.min(final, n);
          if (upto > this.emitted) {
            const cnt = upto - this.emitted, l = new Float32Array(cnt), r = new Float32Array(cnt);
            for (let j = 0; j < cnt; j++) {
              const i = this.emitted + j - this.outStart, d = this.norm[i] > 1e-8 ? 1 / this.norm[i] : 0;
              l[j] = this.acc[0][i] * d; r[j] = this.acc[1][i] * d;
            }
            await emit(l, r, this.emitted);
            this.emitted = upto;
          }
          const drop = final - this.outStart;
          for (const arr of [this.acc[0], this.acc[1], this.norm]) { arr.copyWithin(0, drop); arr.fill(0, this.outLen - drop); }
          this.outStart = final;
        }
        for (let c = 0; c < 2; c++) this.vAcc[prev][c].fill(0), this.aAcc[prev][c].fill(0);
        // (önceki yuva bir sonraki blokta "şimdiki" olur ve baştan yazılır)
        this.b++;
      }
    }
    _stftBlock(srcL, srcR, start, n, spec, mag) {
      const { N, HOP, HALF, BINS } = SPL, re = this.re, im = this.im, w = this.w;
      for (let u = 0; u < HALF; u++) {
        const o = start + u * HOP;
        for (let i = 0; i < N; i++) { const g = o + i, ok = g >= 0 && g < n; re[i] = ok ? srcL[g] * w[i] : 0; im[i] = ok ? srcR[g] * w[i] : 0; }
        this.fft.forward(re, im);
        const so = u * BINS * 2, mo = u * BINS;
        for (let k = 0; k < BINS; k++) {
          const nk = (N - k) % N, zr = re[k], zi = im[k], cr = re[nk], ci = -im[nk];
          let lr = (zr + cr) / 2, li = (zi + ci) / 2, rr = (zi - ci) / 2, ri = -(zr - cr) / 2;
          if (k === 0) { li = 0; ri = 0; }
          spec[0][so + 2 * k] = lr; spec[0][so + 2 * k + 1] = li; spec[1][so + 2 * k] = rr; spec[1][so + 2 * k + 1] = ri;
          mag[0][mo + k] = Math.hypot(lr, li); mag[1][mo + k] = Math.hypot(rr, ri);
        }
      }
    }
    _istftBlock(spec, vAcc, aAcc, off) {
      const { N, HOP, HALF, BINS } = SPL, re = this.re, im = this.im, w = this.w;
      for (let u = 0; u < HALF; u++) {
        re.fill(0); im.fill(0);
        const so = u * BINS * 2, mo = u * BINS;
        for (let k = 0; k < BINS; k++) {
          const gl = vAcc[0][mo + k] ** 2 / (vAcc[0][mo + k] ** 2 + aAcc[0][mo + k] ** 2 + 1e-10);
          const gr = vAcc[1][mo + k] ** 2 / (vAcc[1][mo + k] ** 2 + aAcc[1][mo + k] ** 2 + 1e-10);
          const lr = spec[0][so + 2 * k] * gl, li = spec[0][so + 2 * k + 1] * gl, rr = spec[1][so + 2 * k] * gr, ri = spec[1][so + 2 * k + 1] * gr;
          re[k] = lr - ri; im[k] = li + rr;
          if (k > 0) { re[N - k] = lr + ri; im[N - k] = -li + rr; }
        }
        this.fft.inverse(re, im);
        const p = off + u * HOP;
        for (let i = 0; i < N; i++) { this.acc[0][p + i] += re[i] * w[i]; this.acc[1][p + i] += im[i] * w[i]; }
      }
    }
  }

  // ---------------------------------------------------------------- Yeniden örnekleme (Resampler.kt): pencereli sinc, Kaiser
  function besselI0(x) { let s = 1, t = 1, k = 1; while (t > 1e-12 * s) { const h = x / (2 * k); t *= h * h; s += t; k++; } return s; }
  const gcd = (a, b) => (b === 0 ? a : gcd(b, a % b));
  class Resampler {
    constructor(inRate, outRate, zc = 32, beta = 8.0) {
      const g = gcd(inRate, outRate); this.l = outRate / g; this.m = inRate / g;
      const fc = Math.min(1, this.l / this.m) * 0.95; this.half = Math.ceil(zc / fc); this.taps = 2 * this.half;
      this.table = new Float32Array(this.l * this.taps); const i0b = besselI0(beta);
      for (let ph = 0; ph < this.l; ph++) {
        const frac = ph / this.l, row = new Float64Array(this.taps); let sum = 0;
        for (let j = 0; j < this.taps; j++) {
          const t = (j - this.half + 1) - frac, x = fc * t, sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x), r = t / this.half;
          const win = r <= -1 || r >= 1 ? 0 : besselI0(beta * Math.sqrt(1 - r * r)) / i0b;
          row[j] = fc * sinc * win; sum += row[j];
        }
        for (let j = 0; j < this.taps; j++) this.table[ph * this.taps + j] = row[j] / sum;
      }
      this.buf = new Float32Array(1 << 16); this.len = this.half - 1; this.bufStart = -(this.half - 1); this.inTotal = 0; this.k = 0;
    }
    process(x, n, emit) { this._ensure(this.len + n); this.buf.set(x.subarray(0, n), this.len); this.len += n; this.inTotal += n; this._drain(false, emit); }
    flush(emit) { this._ensure(this.len + this.taps); this.buf.fill(0, this.len, this.len + this.taps); this.len += this.taps; this._drain(true, emit); }
    _drain(final, emit) {
      const { l, m, half, taps, table } = this, totalOut = final ? Math.ceil(this.inTotal * l / m) : Infinity, out = [];
      while (this.k < totalOut) {
        const pos = this.k * m, n0 = Math.floor(pos / l), ph = pos - n0 * l, first = n0 - half + 1, last = n0 + half;
        if (last - this.bufStart >= this.len) break;
        const bi = first - this.bufStart, base = ph * taps; let acc = 0;
        for (let j = 0; j < taps; j++) acc += this.buf[bi + j] * table[base + j];
        out.push(acc); this.k++;
      }
      if (out.length) emit(Float32Array.from(out));
      const need = Math.floor((this.k * m) / l) - half + 1, drop = Math.max(0, Math.min(this.len, need - this.bufStart));
      if (drop > 0) { this.buf.copyWithin(0, drop, this.len); this.len -= drop; this.bufStart += drop; }
    }
    _ensure(c) { if (c > this.buf.length) { const b = new Float32Array(Math.max(c, this.buf.length * 2)); b.set(this.buf.subarray(0, this.len)); this.buf = b; } }
  }

  // ---------------------------------------------------------------- Kapı (Gate.kt, StreamGate.kt)
  const VAD_SR = 16000, VAD_FRAME = 512;
  function framesToSegments(p, n, on = 0.5, off = 0.35, minSpeech = 0.15, minSilence = 0.25) {
    const hop = VAD_FRAME / VAD_SR, segs = []; let active = false, start = 0;
    for (let i = 0; i < n; i++) { if (!active && p[i] >= on) { active = true; start = i; } else if (active && p[i] < off) { segs.push([start * hop, i * hop]); active = false; } }
    if (active) segs.push([start * hop, n * hop]);
    const merged = [];
    for (const s of segs) { if (merged.length && s[0] - merged[merged.length - 1][1] < minSilence) merged[merged.length - 1][1] = s[1]; else merged.push(s); }
    return merged.filter((s) => s[1] - s[0] >= minSpeech);
  }
  function mergeSegments(segs, gap) {
    const out = [];
    for (const s of [...segs].sort((a, b) => a[0] - b[0] || a[1] - b[1])) { if (out.length && s[0] - out[out.length - 1][1] <= gap) out[out.length - 1][1] = Math.max(out[out.length - 1][1], s[1]); else out.push([s[0], s[1]]); }
    return out;
  }
  function levelSegments(lv, n, hopS = 0.025, relDb = -40, absFloor = -70, minGap = 0.3, minLen = 0.05) {
    const loud = []; for (let i = 0; i < n; i++) if (lv[i] > absFloor) loud.push(lv[i]);
    if (!loud.length) return [];
    loud.sort((a, b) => a - b); const pos = 0.95 * (loud.length - 1), lo = Math.floor(pos), hi = Math.min(lo + 1, loud.length - 1);
    const thr = Math.max(absFloor, loud[lo] + (loud[hi] - loud[lo]) * (pos - lo) + relDb), segs = []; let start = -1;
    for (let i = 0; i < n; i++) { const a = lv[i] > thr; if (a && start < 0) start = i; else if (!a && start >= 0) { segs.push([start * hopS, i * hopS]); start = -1; } }
    if (start >= 0) segs.push([start * hopS, n * hopS]);
    return mergeSegments(segs, minGap).filter((s) => s[1] - s[0] >= minLen);
  }
  class LevelMeter {
    constructor() { this.win = Math.floor(0.05 * SR); this.hop = Math.floor(0.025 * SR); this.carry = new Float32Array(0); this.levels = []; }
    feed(x) {
      const buf = new Float32Array(this.carry.length + x.length); buf.set(this.carry); buf.set(x, this.carry.length);
      const frames = buf.length < this.win ? 0 : 1 + Math.floor((buf.length - this.win) / this.hop);
      for (let f = 0; f < frames; f++) { let e = 0; const o = f * this.hop; for (let i = 0; i < this.win; i++) e += buf[o + i] * buf[o + i]; this.levels.push(20 * Math.log10(Math.sqrt(e / this.win + 1e-20))); }
      this.carry = buf.slice(frames * this.hop);
    }
  }
  class GainEnvelope {
    constructor(segs, total, pre = 0.12, post = 0.22, ramp = 0.04, floor = 0) {
      this.r = Math.max(1, Math.floor(ramp * SR)); this.floor = floor; this.total = total;
      this.up = new Float32Array(this.r); for (let i = 0; i < this.r; i++) this.up[i] = this.r === 1 ? 0 : 0.5 - 0.5 * Math.cos(Math.PI * i / (this.r - 1));
      this.spans = segs.map(([s, e]) => [Math.max(0, Math.trunc((s - pre) * SR)), Math.min(total, Math.trunc((e + post) * SR))]).filter(([a, b]) => b > a).sort((x, y) => x[0] - y[0]);
    }
    fill(start, out, n) {
      out.fill(this.floor, 0, n); const end = start + n, r = this.r, f = this.floor;
      for (const [a, b] of this.spans) {
        if (b + r <= start || a - r >= end) continue;
        const lo = Math.max(start, Math.max(0, a - r)), hi = Math.min(end, Math.min(this.total, b + r));
        for (let p = lo; p < hi; p++) {
          const g = p < a ? this.up[r - (a - p)] * (1 - f) + f : p < b ? 1 : this.up[r - 1 - (p - b)] * (1 - f) + f;
          if (g > out[p - start]) out[p - start] = g;
        }
      }
    }
  }
  /** Silero VAD: prob(frame512) → Promise<number>. 44,1 kHz → 16 kHz, 512'lik kareler. */
  class VadTracker {
    constructor(prob) { this.prob = prob; this.rs = new Resampler(SR, VAD_SR); this.pending = new Float32Array(VAD_FRAME); this.plen = 0; this.probs = []; this.q = []; }
    _push(b) { let i = 0; while (i < b.length) { const k = Math.min(VAD_FRAME - this.plen, b.length - i); this.pending.set(b.subarray(i, i + k), this.plen); this.plen += k; i += k; if (this.plen === VAD_FRAME) { this.q.push(this.pending.slice()); this.plen = 0; } } }
    async feed(mono) { this.rs.process(mono, mono.length, (b) => this._push(b)); await this._run(); }
    async finish() { this.rs.flush((b) => this._push(b)); if (this.plen > 0) { this.pending.fill(0, this.plen); this.q.push(this.pending.slice()); this.plen = 0; } await this._run(); }
    async _run() { while (this.q.length) this.probs.push(await this.prob(this.q.shift())); }
  }
  class StreamGate {
    constructor(vadProb, sink) { this.tr = vadProb ? new VadTracker(vadProb) : null; this.meter = vadProb ? null : new LevelMeter(); this.sink = sink; this.pl = []; this.pr = []; this.pending = 0; this.done = 0; }
    async write(l, r) {
      this.pl.push(l); this.pr.push(r); this.pending += l.length;
      const mono = new Float32Array(l.length); for (let i = 0; i < l.length; i++) mono[i] = (l[i] + r[i]) * 0.5;
      if (this.tr) await this.tr.feed(mono); else this.meter.feed(mono);
      await this._emit(this.pending - Math.floor(StreamGate.MARGIN * SR));
    }
    async finish() { if (this.tr) await this.tr.finish(); await this._emit(this.pending); }
    async _emit(n) {
      if (n <= 0) return;
      const segs = this.tr ? framesToSegments(this.tr.probs, this.tr.probs.length) : levelSegments(this.meter.levels, this.meter.levels.length);
      const L = new Float32Array(this.pending), R = new Float32Array(this.pending); let o = 0;
      for (let i = 0; i < this.pl.length; i++) { L.set(this.pl[i], o); R.set(this.pr[i], o); o += this.pl[i].length; }
      const g = new Float32Array(n); new GainEnvelope(segs, this.done + this.pending).fill(this.done, g, n);
      const ol = new Float32Array(n), or = new Float32Array(n);
      for (let i = 0; i < n; i++) { ol[i] = Math.max(-0.999, Math.min(0.999, L[i] * g[i])); or[i] = Math.max(-0.999, Math.min(0.999, R[i] * g[i])); }
      await this.sink(ol, or, this.done);
      this.pl = [L.slice(n)]; this.pr = [R.slice(n)]; this.pending -= n; this.done += n;
    }
  }
  StreamGate.MARGIN = 1.0;

  const api = { SR, FFT, MdxStft, MdxSeparator, SpleeterSeparator, SPL, Resampler, framesToSegments, levelSegments, LevelMeter, GainEnvelope, VadTracker, StreamGate };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.KalamDSP = api;
})(typeof self !== 'undefined' ? self : this);
