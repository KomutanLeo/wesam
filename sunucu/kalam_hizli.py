"""Kalam hızlı sunucu: YouTube bağlantısı → müziksiz video, ekran kartında (GPU).

Zincir telefondaki "Temiz" ile aynıdır: MDX-Net (UVR_MDXNET_9482) → Spleeter 2stems (kalan müzik izi) →
Silero VAD kapısı. Modeller onnx2torch ile PyTorch'a çevrilir (ONNX Runtime'a göre fark ≈ 112 dB, yani yok),
böylece Colab'daki hazır PyTorch + CUDA ile çalışır; STFT/iSTFT de ekran kartında, parçalar toplu işlenir.

Ses parça parça (120 sn) işlenir; ekran kartı bir sonraki parçayı ayırırken işlemci bir öncekini kapıdan geçirip
Opus'a kodlar. Görüntü ses işlenirken iner; sonunda yeniden kodlamadan birleştirilir.

Çalıştırma:  python kalam_hizli.py --port 8000     (ortam: KALAM_DATA, KALAM_MODELS, KALAM_PASSWORD)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import math
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import traceback
import urllib.request
import uuid
from urllib.parse import urlparse

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

SR = 44100
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("KALAM_DATA", os.path.join(HERE, "data"))
MODELS = os.environ.get("KALAM_MODELS", os.path.join(HERE, "models"))
PASSWORD = os.environ.get("KALAM_PASSWORD", "")
COOKIES = os.environ.get("KALAM_YT_COOKIES", "")
MODEL_BASE = os.environ.get("KALAM_MODEL_BASE", "https://github.com/KomutanLeo/wesam/raw/main/docs/models/")
MODEL_FILES = {"mdx": ("mdx9482.onnx", 29704436), "sv": ("spleeter_vocals.onnx", 39318336),
               "sa": ("spleeter_accompaniment.onnx", 39318343), "vad": ("silero_vad.onnx", 2204103)}
MAX_SECONDS = 3 * 3600
KEEP_HOURS = 24
SEG_SECONDS, FIRST_SECONDS, CTX_SECONDS, XF_SECONDS = 120.0, 30.0, 8.0, 1.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ====================================================================== modeller
def ensure_models() -> dict:
    os.makedirs(MODELS, exist_ok=True)
    paths = {}
    for key, (name, size) in MODEL_FILES.items():
        p = os.path.join(MODELS, name)
        if not (os.path.exists(p) and os.path.getsize(p) == size):
            tmp = p + ".part"
            for attempt in range(4):
                try:
                    urllib.request.urlretrieve(MODEL_BASE + name, tmp)
                    if os.path.getsize(tmp) == size:
                        break
                except Exception as exc:  # ağ hatası: yeniden dene
                    log("model indirme hatası", name, exc)
                time.sleep(2 ** attempt)
            if not os.path.exists(tmp) or os.path.getsize(tmp) != size:
                raise RuntimeError(f"model indirilemedi: {name}")
            os.replace(tmp, p)
        paths[key] = p
    return paths


def to_torch(path: str, dev: str):
    import onnx
    import onnx2torch
    return onnx2torch.convert(onnx.load(path)).eval().to(dev)


def snr_db(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float(10 * torch.log10((a ** 2).sum() / (((a - b) ** 2).sum() + 1e-30) + 1e-30))


class Separator:
    """MDX → Spleeter (toplu, ekran kartında)."""
    NFFT, HOP, DF, DT = 6144, 1024, 2048, 256
    SN, SHOP, SBINS, HALF = 4096, 1024, 1024, 256

    def __init__(self, paths: dict, dev: str):
        self.dev = dev
        self.mdx = to_torch(paths["mdx"], dev)
        self.sv, self.sa = to_torch(paths["sv"], dev), to_torch(paths["sa"], dev)
        self.chunk = self.HOP * (self.DT - 1)
        self.trim = self.NFFT // 2
        self.ov = int(0.1 * self.chunk)
        self.step = self.chunk - self.ov
        w = torch.ones(self.chunk)
        i = torch.arange(self.ov, dtype=torch.float64)
        r = (0.5 - 0.5 * torch.cos(math.pi * (i + 0.5) / self.ov)).float()
        w[: self.ov] = r
        w[self.chunk - self.ov:] = r.flip(0)
        self.win = w.to(dev)
        self.mwin = torch.hann_window(self.NFFT, periodic=True, device=dev)
        self.swin = torch.hann_window(self.SN, periodic=True, device=dev)
        self.ramp = ((torch.arange(self.HALF, device=dev) + 0.5) / self.HALF)[:, None]
        self.half = False
        self.mdx_batch = 4 if dev == "cuda" else 1
        self.spl_batch = 8 if dev == "cuda" else 2
        if dev == "cuda":
            torch.backends.cudnn.benchmark = True
            self._calibrate()

    def _run(self, model, x):
        with torch.inference_mode():
            if self.half:
                with torch.autocast("cuda", dtype=torch.float16):
                    return model(x).float()
            return model(x)

    def _calibrate(self):
        """Yarım duyarlıklı (fp16) hesap ekran kartında 2-4 kat hızlıdır; sonucu tam duyarlıkla karşılaştırıp
        yalnız gerçekten aynıysa kullanır. Ayrıca ilk çalıştırmanın yavaşlığını (cudnn ayarı) burada öder."""
        g = torch.Generator().manual_seed(1)
        t = torch.arange(30 * SR) / SR
        sig = 0.3 * torch.sin(2 * math.pi * 220 * t) * (1 + torch.sin(2 * math.pi * 0.5 * t)) + 0.05 * torch.randn(len(t), generator=g)
        x = torch.stack([sig, sig.roll(300)]).to(self.dev)
        self.half = False
        ref = self.separate(x)
        torch.cuda.synchronize()
        self.half = True
        try:
            got = self.separate(x)
            q = snr_db(ref, got)
        except Exception as exc:
            log("fp16 denemesi başarısız:", exc)
            q = -1
        self.half = q > 40
        log(f"yarım duyarlık uyumu {q:.1f} dB → {'fp16' if self.half else 'fp32'}")
        for _ in range(2):  # ısınma
            self.separate(x)
        torch.cuda.synchronize()

    # ---------------------------------------------------------------- MDX
    def mdx_sep(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        peak = float(x.abs().max())
        scale = 0.9 / peak if peak > 0.9 else 1.0
        gen = self.chunk - 2 * self.trim
        padded = self.trim + n + (gen + self.trim - n % gen)
        k_total = math.ceil(padded / self.step)
        total = (k_total - 1) * self.step + self.chunk
        buf = torch.zeros(2, total, device=self.dev)
        buf[:, self.trim:self.trim + n] = x * scale
        acc = torch.zeros(2, total, device=self.dev)
        div = torch.zeros(total, device=self.dev)
        B, F, T, nfft = self.mdx_batch, self.DF, self.DT, self.NFFT
        for k0 in range(0, k_total, B):
            ks = list(range(k0, min(k0 + B, k_total)))
            frames = torch.stack([buf[:, k * self.step:k * self.step + self.chunk] for k in ks])
            nb = len(ks)
            if nb < B:  # sabit boyut: ekran kartı ayarı yeniden yapılmasın
                frames = torch.cat([frames, frames.new_zeros(B - nb, 2, self.chunk)])
            spec = torch.stft(frames.reshape(B * 2, self.chunk), nfft, self.HOP, window=self.mwin, center=True,
                              pad_mode="reflect", return_complex=True)[:, :F]
            spec = torch.view_as_real(spec).reshape(B, 2, F, T, 2).permute(0, 1, 4, 2, 3).reshape(B, 4, F, T)
            spec = spec.contiguous()
            spec[:, :, :3] = 0
            pred = self._run(self.mdx, spec)
            pred = pred.reshape(B, 2, 2, F, T).permute(0, 1, 3, 4, 2).contiguous()
            c = torch.view_as_complex(pred).reshape(B * 2, F, T)
            c = torch.cat([c, c.new_zeros(B * 2, nfft // 2 + 1 - F, T)], 1)
            y = torch.istft(c, nfft, self.HOP, window=self.mwin, center=True, length=self.chunk).reshape(B, 2, -1)
            for j, k in enumerate(ks):
                w = self.win
                if k == 0:
                    w = w.clone()
                    w[: self.ov] = 1
                s = k * self.step
                acc[:, s:s + self.chunk] += y[j] * w
                div[s:s + self.chunk] += w
        return acc[:, self.trim:self.trim + n] / div[self.trim:self.trim + n].clamp_min(1e-8) / scale

    # ---------------------------------------------------------------- Spleeter (örtüşen pencereler, Wiener maske)
    def spleeter(self, y: torch.Tensor) -> torch.Tensor:
        n = y.shape[1]
        N, HOP, BINS, H = self.SN, self.SHOP, self.SBINS, self.HALF
        nb = math.ceil((n + N // 2) / (H * HOP))  # telefondaki akış döngüsüyle aynı blok sayısı
        fr = nb * H
        z = torch.nn.functional.pad(y, (0, max(0, (fr - 1) * HOP - n)))  # stft(center) kare sayısı = 1 + len//HOP
        S = torch.stft(z, N, HOP, window=self.swin, center=True, pad_mode="constant", return_complex=True)[:, :, :fr]
        mag = S[:, :BINS].abs().transpose(1, 2)  # [2, fr, BINS]
        M = torch.nn.functional.pad(mag, (0, 0, H, H))  # baş ve sonda birer boş blok
        win = M.unfold(1, 2 * H, H).permute(0, 1, 3, 2)  # [2, nb+1, 512, BINS]
        W = win.shape[1]
        V = torch.zeros(2, nb, H, BINS, device=self.dev)
        A = torch.zeros(2, nb, H, BINS, device=self.dev)
        Bt = self.spl_batch
        for w0 in range(0, W, Bt):
            ws = min(Bt, W - w0)
            x = win[:, w0:w0 + ws]
            if ws < Bt:
                x = torch.cat([x, x.new_zeros(2, Bt - ws, 2 * H, BINS)], 1)
            x = x.contiguous()
            v, a = self._run(self.sv, x)[:, :ws], self._run(self.sa, x)[:, :ws]
            for j in range(ws):
                b = w0 + j  # pencere b: blok b-1 (ilk yarı) ve blok b (ikinci yarı)
                if b - 1 >= 0:
                    V[:, b - 1] += self.ramp * v[:, j, :H]
                    A[:, b - 1] += self.ramp * a[:, j, :H]
                if b < nb:
                    V[:, b] += (1 - self.ramp) * v[:, j, H:]
                    A[:, b] += (1 - self.ramp) * a[:, j, H:]
        V, A = V.reshape(2, fr, BINS), A.reshape(2, fr, BINS)
        mask = (V * V / (V * V + A * A + 1e-10)).transpose(1, 2)  # [2, BINS, fr]
        X = S.clone()
        X[:, :BINS] *= mask
        X[:, BINS:] = 0
        out = torch.istft(X, N, HOP, window=self.swin, center=True, length=z.shape[1])
        return out[:, :n]

    def separate(self, x: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self.spleeter(self.mdx_sep(x))


# ====================================================================== kapı (Silero VAD / seviye)
def frames_to_segments(p, on=0.5, off=0.35, min_speech=0.15, min_silence=0.25, hop=512 / 16000):
    segs, active, start = [], False, 0
    for i, v in enumerate(p):
        if not active and v >= on:
            active, start = True, i
        elif active and v < off:
            segs.append([start * hop, i * hop])
            active = False
    if active:
        segs.append([start * hop, len(p) * hop])
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < min_silence:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [s for s in merged if s[1] - s[0] >= min_speech]


def level_segments(levels, hop=0.025, rel_db=-40.0, abs_floor=-70.0, min_gap=0.3, min_len=0.05):
    lv = np.asarray(levels)
    loud = lv[lv > abs_floor]
    if not len(loud):
        return []
    thr = max(abs_floor, float(np.percentile(loud, 95)) + rel_db)
    act = lv > thr
    segs, start = [], None
    for i, a in enumerate(act):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append([start * hop, i * hop])
            start = None
    if start is not None:
        segs.append([start * hop, len(act) * hop])
    out = []
    for s in segs:
        if out and s[0] - out[-1][1] <= min_gap:
            out[-1][1] = max(out[-1][1], s[1])
        else:
            out.append(s)
    return [s for s in out if s[1] - s[0] >= min_len]


def gain(start: int, n: int, segs, total: int, pre=0.12, post=0.22, ramp=0.04) -> np.ndarray:
    g = np.zeros(n, np.float32)
    r = max(1, int(ramp * SR))
    up = (0.5 - 0.5 * np.cos(np.pi * np.arange(r) / max(1, r - 1))).astype(np.float32)
    end = start + n
    for s, e in segs:
        a, b = max(0, int((s - pre) * SR)), min(total, int((e + post) * SR))
        if b <= a or b + r <= start or a - r >= end:
            continue
        lo, hi = max(start, a), min(end, b)
        if hi > lo:
            g[lo - start:hi - start] = 1
        p0, p1 = max(start, a - r), min(end, a)  # giriş rampası
        if p1 > p0:
            np.maximum(g[p0 - start:p1 - start], up[r - (a - p0):r - (a - p1)], out=g[p0 - start:p1 - start])
        p0, p1 = max(start, b), min(end, b + r)  # çıkış rampası
        if p1 > p0:
            np.maximum(g[p0 - start:p1 - start], up[::-1][p0 - b:p1 - b], out=g[p0 - start:p1 - start])
    return g


class Vad:
    """Silero VAD (ONNX, işlemci). Kesintisiz durumla, 16 kHz'de 512'lik kareler."""

    def __init__(self, path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.sr = np.array(16000, dtype=np.int64)

    def stream(self):
        return _VadStream(self)


class _VadStream:
    def __init__(self, vad):
        import soxr
        self.v = vad
        self.rs = soxr.ResampleStream(SR, 16000, 1, dtype="float32", quality="HQ")
        self.state = np.zeros((2, 1, 128), np.float32)
        self.ctx = np.zeros(64, np.float32)
        self.pending = np.zeros(0, np.float32)
        self.probs = []

    WARM, LANES = 32, 8

    def feed(self, mono: np.ndarray, last=False):
        x = self.rs.resample_chunk(mono.astype(np.float32), last=last)
        buf = np.concatenate([self.pending, x])
        if last and len(buf) % 512:
            buf = np.concatenate([buf, np.zeros(512 - len(buf) % 512, np.float32)])
        k = len(buf) // 512
        if k:
            frames = buf[: k * 512].reshape(k, 512)
            self.probs.extend(self._run(frames))
            self.hist = np.concatenate([getattr(self, "hist", np.zeros((0, 512), np.float32)), frames])[-self.WARM:]
        self.pending = buf[k * 512:]

    def _run(self, frames):
        k = len(frames)
        P = max(1, min(self.LANES, k // 128))
        m = math.ceil(k / P)
        hist = np.concatenate([getattr(self, "hist", np.zeros((0, 512), np.float32)), frames])
        h0 = len(hist) - k
        seqs, warms = [], []
        for p in range(P):
            a, b = p * m, min(k, (p + 1) * m)
            if p == 0:
                seqs.append(frames[a:b]); warms.append(0)
            else:
                w0 = max(0, h0 + a - self.WARM)
                seqs.append(hist[w0:h0 + b]); warms.append(h0 + a - w0)
        L = max(len(q) for q in seqs)
        pads = [L - len(q) for q in seqs]
        state = np.zeros((2, P, 128), np.float32)
        state[:, 0] = self.state[:, 0]
        ctx = np.zeros((P, 64), np.float32)
        ctx[0] = self.ctx
        inp = np.zeros((P, 576), np.float32)
        probs = [[] for _ in range(P)]
        for step in range(L):
            act = []
            for p in range(P):
                i = step - pads[p]
                if i >= 0:
                    inp[p, :64] = ctx[p]
                    inp[p, 64:] = seqs[p][i]
                    act.append((p, i))
            out, ns = self.v.s.run(None, {"input": inp, "state": state, "sr": self.v.sr})
            for p, i in act:
                state[:, p] = ns[:, p]
                ctx[p] = inp[p, -64:]
                if i >= warms[p]:
                    probs[p].append(float(out[p, 0]))
        self.state = state[:, P - 1:P].copy()
        self.ctx = ctx[P - 1].copy()
        return [v for q in probs for v in q]


class StreamGate:
    """Sırayla gelen temiz sesi kapıdan geçirir; karar için 1 sn ileriyi görmesi yeter (telefondakiyle aynı)."""
    MARGIN = SR

    def __init__(self, vad: Vad | None, total: int, sink):
        self.vs = vad.stream() if vad else None
        self.levels, self.carry = [], np.zeros(0, np.float32)
        self.total, self.sink = total, sink
        self.buf = np.zeros((2, 0), np.float32)
        self.done = 0

    def write(self, y: np.ndarray, last=False):
        self.buf = np.concatenate([self.buf, y], 1)
        mono = (y[0] + y[1]) * 0.5
        if self.vs:
            self.vs.feed(mono, last)
        else:
            self._levels(mono)
        n = self.buf.shape[1] if last else self.buf.shape[1] - self.MARGIN
        if n <= 0:
            return
        segs = frames_to_segments(self.vs.probs) if self.vs else level_segments(self.levels)
        g = gain(self.done, n, segs, self.total)
        out = np.clip(self.buf[:, :n] * g, -0.999, 0.999)
        self.sink(out)
        self.buf = self.buf[:, n:]
        self.done += n

    def _levels(self, mono):
        win, hop = int(0.05 * SR), int(0.025 * SR)
        b = np.concatenate([self.carry, mono])
        k = 0 if len(b) < win else 1 + (len(b) - win) // hop
        if k:
            idx = np.arange(win)[None] + hop * np.arange(k)[:, None]
            self.levels.extend((20 * np.log10(np.sqrt((b[idx] ** 2).mean(1) + 1e-20))).tolist())
        self.carry = b[k * hop:]


# ====================================================================== işleme
class Engine:
    def __init__(self):
        self.ready, self.error, self.gpu = False, None, None
        self.lock = threading.Lock()

    def load(self):
        try:
            t0 = time.time()
            paths = ensure_models()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.gpu = torch.cuda.get_device_name(0) if dev == "cuda" else None
            self.sep = Separator(paths, dev)
            self.vad = Vad(paths["vad"])
            self.ready = True
            log(f"modeller hazır ({time.time() - t0:.1f} sn) · {self.gpu or 'GPU YOK (yavaş)'} · "
                f"{'fp16' if self.sep.half else 'fp32'}")
        except Exception as exc:
            self.error = str(exc)
            log("model yükleme hatası:", traceback.format_exc())

    def process(self, src: "Decoder", mode: str, sink, progress, cancelled=lambda: False):
        """src: çözülmekte olan ses (hazır olan kısım hemen işlenir) → sink(parça) sırayla, kapıdan geçmiş temiz ses."""
        ctx, xf = int(CTX_SECONDS * SR), int(XF_SECONDS * SR)
        q: queue.Queue = queue.Queue(maxsize=3)
        err = []

        def consumer():  # işlemci: kapı + kodlayıcıya yazma (ekran kartıyla eş zamanlı)
            try:
                gate = StreamGate(self.vad if mode == "speech" else None, 1 << 62, sink)
                while True:
                    item = q.get()
                    if item is None:
                        break
                    y, last = item
                    gate.write(y, last)
            except Exception as exc:
                err.append(exc)

        th = threading.Thread(target=consumer, daemon=True)
        th.start()
        fade = (0.5 - 0.5 * np.cos(np.pi * (np.arange(xf) + 0.5) / xf)).astype(np.float32)
        tail = None
        dev = self.sep.dev
        i, c0 = 0, 0
        try:
            while True:
                if cancelled() or err:
                    break
                seg = int((FIRST_SECONDS if i == 0 else SEG_SECONDS) * SR)  # ilk parça kısa: izleme çabuk başlasın
                src.wait(c0 + seg + ctx)
                n = src.n if src.done else 1 << 62
                if c0 >= n and i > 0:
                    break
                n = src.n if src.done else n
                c1 = min(n, c0 + seg)
                last = c1 >= n
                a, b = max(0, c0 - ctx), min(n, c1 + ctx)
                with self.lock:
                    xs = torch.from_numpy(np.ascontiguousarray(src.x[:, a:b])).to(dev, non_blocking=True)
                    ys = self.sep.separate(xs).cpu().numpy()
                lo = c0 - a  # çekirdeğin parça içindeki başlangıcı
                core_end = (c1 - a) if last else (c1 - a - xf // 2)
                core_start = lo if i == 0 else lo - xf // 2
                out = ys[:, core_start:core_end].copy()
                if tail is not None:  # önceki parçayla yumuşak geçiş
                    m = min(xf, out.shape[1], tail.shape[1])
                    out[:, :m] = tail[:, :m] * fade[::-1][:m] + out[:, :m] * fade[:m]
                tail = None if last else ys[:, c1 - a - xf // 2:c1 - a + xf // 2].copy()
                q.put((out, last))
                progress(min(1.0, c1 / max(1, src.estimate)))
                if last:
                    break
                i, c0 = i + 1, c1
        finally:
            q.put(None)
            th.join()
        if err:
            raise err[0]


# ====================================================================== YouTube
ALLOWED_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be",
                 "www.youtu.be", "youtube-nocookie.com", "www.youtube-nocookie.com"}
_URL_RE = re.compile(r"(?<![\w./:-])(?:https?://)?(?:www\.|m\.|music\.)?"
                     r"(?:youtube\.com|youtu\.be|youtube-nocookie\.com)/\S+", re.IGNORECASE)
VIDEO_FMT = "bv*[height<=480][vcodec^=avc1][ext=mp4]/bv*[height<=480][ext=mp4]/bv*[height<=480]/b[height<=480]/b"
AUDIO_FMT = "ba[ext=m4a]/ba/b"


class UserError(Exception):
    def __init__(self, code, detail=""):
        super().__init__(code)
        self.code, self.detail = code, detail


def validate_url(url: str) -> str:
    url = (url or "").strip()
    m = _URL_RE.search(url)
    if m:
        url = m.group(0).rstrip(".,;)]}>\"'")
    if not url or len(url) > 500:
        raise UserError("invalid_url")
    if not re.match(r"^https?://", url):
        url = "https://" + url
    if (urlparse(url).hostname or "").lower() not in ALLOWED_HOSTS:
        raise UserError("invalid_url")
    return url


def map_yt_error(exc: Exception) -> UserError:
    low = str(exc).lower()
    if "confirm your age" in low or "age-restricted" in low:
        return UserError("youtube_age", str(exc)[:300])
    if ("confirm you" in low and "bot" in low) or "sign in" in low or "429" in low:
        return UserError("youtube_bot_check", str(exc)[:300])
    if "private" in low:
        return UserError("youtube_private", str(exc)[:300])
    if "unavailable" in low or "not available" in low:
        return UserError("youtube_unavailable", str(exc)[:300])
    return UserError("youtube_failed", str(exc)[:300])


def yt_opts():
    o = {"quiet": True, "no_warnings": True, "noplaylist": True, "socket_timeout": 30, "retries": 5,
         "fragment_retries": 10, "noprogress": True, "cachedir": os.path.join(DATA, "ytdlp-cache")}
    if COOKIES and os.path.exists(COOKIES):
        o["cookiefile"] = COOKIES
    return o


def yt_info(url: str) -> dict:
    import yt_dlp
    try:
        with yt_dlp.YoutubeDL(yt_opts()) as y:
            info = y.extract_info(url, download=False, process=False)
    except Exception as exc:
        raise map_yt_error(exc) from exc
    if info.get("_type") in ("playlist", "multi_video"):
        raise UserError("youtube_playlist")
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
        raise UserError("youtube_live")
    return info


def yt_select(info: dict, fmt: str) -> dict:
    """yt-dlp'nin biçim seçimi (indirmeden): adres, üstbilgiler, uzantı."""
    import yt_dlp
    with yt_dlp.YoutubeDL({**yt_opts(), "format": fmt}) as y:
        r = y.process_ie_result(copy.deepcopy(info), download=False)
    if r.get("requested_formats"):
        r = r["requested_formats"][0]
    if not r.get("url"):
        raise UserError("youtube_failed", "biçim adresi yok")
    return r


class LiveFile:
    """İnmekte olan dosya: yazılan kısım hemen okunabilir (oynatıcı ve çözücü indirme bitmeden başlar)."""

    def __init__(self, path):
        self.path, self.total, self.size, self.done, self.error = path, -1, 0, False, None
        self.cv = threading.Condition()
        open(path, "wb").close()

    def advance(self, k):
        with self.cv:
            self.size += k
            self.cv.notify_all()

    def finish(self, error=None):
        with self.cv:
            self.done, self.error = True, error
            if not error:
                self.total = self.size
            self.cv.notify_all()

    def wait(self, upto, timeout=None):
        """upto bayta kadar hazır olana dek bekler; hazır olan sona kadarki boyutu döndürür."""
        end = time.time() + (timeout or 1e9)
        with self.cv:
            while not self.done and self.size < upto and time.time() < end:
                self.cv.wait(1)
            return self.size


def http_fetch(fmt: dict, live: LiveFile, cancelled, chunk=10 << 20):
    """Telefondaki uygulamayla aynı: 10 MB'lık aralıklarla sırayla indir (YouTube büyük tek istekleri yavaşlatır)."""
    headers = dict(fmt.get("http_headers") or {})
    headers["Accept-Encoding"] = "identity"
    pos, failures = 0, 0
    with open(live.path, "r+b") as f:
        while live.total < 0 or pos < live.total:
            if cancelled():
                raise UserError("cancelled")
            req = urllib.request.Request(fmt["url"], headers={**headers, "Range": f"bytes={pos}-{pos + chunk - 1}"})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    if r.status not in (200, 206):
                        raise OSError(f"HTTP {r.status}")
                    if live.total < 0:
                        cr = r.headers.get("Content-Range") or ""
                        tot = int(cr.rsplit("/", 1)[1]) if "/" in cr and cr.rsplit("/", 1)[1].isdigit() else \
                            int(r.headers.get("Content-Length") or -1)
                        with live.cv:
                            live.total = tot
                    f.seek(pos)
                    while True:
                        b = r.read(1 << 16)
                        if not b:
                            break
                        f.write(b)
                        f.flush()
                        pos += len(b)
                        live.advance(len(b))
                        if cancelled():
                            raise UserError("cancelled")
                failures = 0
                if r.status == 200:  # aralık desteklenmedi: tek yanıtta bitti
                    break
            except (OSError, TimeoutError) as exc:  # HTTPError dahil
                if getattr(exc, "code", None) in (403, 404, 410):
                    raise UserError("youtube_failed", f"HTTP {exc.code}") from exc
                failures += 1
                if failures > 6:
                    raise UserError("youtube_failed", str(exc)[:200]) from exc
                time.sleep(0.5 * failures)
    live.finish()


def yt_stream(info: dict, fmt_spec: str, dest: str, name: str, cancelled) -> LiveFile:
    """Seçilen biçimi arka planda indirmeye başlar; doğrudan indirme olmazsa yt-dlp'ye döner."""
    fmt = yt_select(info, fmt_spec)
    live = LiveFile(os.path.join(dest, f"{name}.{fmt.get('ext') or 'bin'}"))
    live.ext = fmt.get("ext") or ""

    def run():
        try:
            http_fetch(fmt, live, cancelled)
        except UserError as exc:
            if exc.code == "cancelled":
                return live.finish("cancelled")
            log("doğrudan indirme olmadı, yt-dlp ile:", exc.detail[:150])
            try:
                live.size, live.total = 0, -1
                path = yt_download(info, fmt_spec, dest, name + "_ytdlp", cancelled)
                os.replace(path, live.path)
                with live.cv:
                    live.size = os.path.getsize(live.path)
                live.finish()
            except Exception as exc2:
                live.finish(exc2)
        except Exception as exc:
            live.finish(exc)
    threading.Thread(target=run, daemon=True).start()
    return live


def yt_download(info: dict, fmt: str, dest: str, name: str, cancelled) -> str:
    import yt_dlp

    def hook(d):
        if cancelled():
            raise yt_dlp.utils.DownloadCancelled()
    o = {**yt_opts(), "format": fmt, "outtmpl": os.path.join(dest, name + ".%(ext)s"), "progress_hooks": [hook],
         "http_chunk_size": 10 * 1024 * 1024}
    try:
        with yt_dlp.YoutubeDL(o) as y:
            r = y.process_ie_result(copy.deepcopy(info), download=True)
            path = y.prepare_filename(r)
    except Exception as exc:
        raise map_yt_error(exc) from exc
    if os.path.exists(path):
        return path
    for f in os.listdir(dest):
        if f.startswith(name + "."):
            return os.path.join(dest, f)
    raise UserError("youtube_failed", "indirilen dosya bulunamadı")


# ====================================================================== işler
PIECE_SECONDS = 20  # izlerken tarayıcıya giden temiz ses parçaları


class Pieces:
    """Kapıdan çıkan temiz sesi 20 sn'lik Opus parçalarına böler (sırayla, ayrı iş parçacığında kodlanır)."""

    def __init__(self, job):
        self.job, self.n = job, PIECE_SECONDS * SR
        self.buf = np.zeros((2, 0), np.float32)
        self.q: queue.Queue = queue.Queue()
        self.th = threading.Thread(target=self._enc, daemon=True)
        self.th.start()

    def write(self, y):
        self.buf = np.concatenate([self.buf, y], 1)
        while self.buf.shape[1] >= self.n:
            self.q.put(self.buf[:, :self.n].copy())
            self.buf = self.buf[:, self.n:]

    def close(self):
        if self.buf.shape[1]:
            self.q.put(self.buf)
        self.q.put(None)
        self.th.join()

    def _enc(self):
        k = 0
        while True:
            y = self.q.get()
            if y is None:
                return
            out = os.path.join(self.job.dir, f"piece_{k:04d}.ogg")
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
                                "-c:a", "libopus", "-b:a", "96k", "-compression_level", "0", "-ar", "48000", out + ".tmp.ogg"],
                               input=np.ascontiguousarray(y.T, dtype=np.float32).tobytes(), capture_output=True)
            if r.returncode == 0:
                os.replace(out + ".tmp.ogg", out)
            k += 1
            self.job.pieces = k
            if k == 1:
                self.job.first_piece = round(time.time() - self.job.created, 1)


class Job:
    def __init__(self, jid, url, mode, upload=None):
        self.id, self.url, self.mode, self.upload = jid, url, mode, upload
        self.dir = os.path.join(DATA, "jobs", jid)
        self.status, self.stage, self.progress = "queued", "queued", 0.0
        self.title, self.duration, self.error, self.detail = "", 0.0, None, ""
        self.timings, self.created, self.has_video = {}, time.time(), False
        self.pieces, self.video = 0, None  # video: inmekte olan görüntü (LiveFile)
        self.cancel = False

    def public(self):
        d = {k: getattr(self, k) for k in ("id", "status", "stage", "progress", "title", "duration", "error",
                                           "detail", "timings", "has_video", "mode", "pieces")}
        d["piece_seconds"] = PIECE_SECONDS
        v = self.video
        d["video_live"] = bool(v and not v.error and (v.total > 0 or v.done) and v.size > 0)
        d["total"] = round(sum(self.timings.values()), 1) if self.status == "done" else None
        return d


class Jobs:
    def __init__(self, engine: Engine):
        self.e = engine
        self.jobs: dict[str, Job] = {}
        self.by_key: dict[str, str] = {}
        self.lock = threading.Lock()

    def create(self, url=None, mode="speech", upload=None) -> Job:
        mode = "recitation" if mode == "recitation" else "speech"
        if url:
            url = validate_url(url)
            key = hashlib.sha1(f"{url}|{mode}".encode()).hexdigest()
            with self.lock:
                old = self.jobs.get(self.by_key.get(key, ""))
                if old and old.status in ("queued", "running", "done"):
                    return old
        jid = uuid.uuid4().hex[:12]
        job = Job(jid, url, mode, upload)
        os.makedirs(job.dir, exist_ok=True)
        with self.lock:
            self.jobs[jid] = job
            if url:
                self.by_key[key] = jid
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def _lap(self, job, name, t0):
        job.timings[name] = round(time.time() - t0, 1)
        return time.time()

    def _run(self, job: Job):
        job.status = "running"
        t = time.time()
        cancelled = lambda: job.cancel  # noqa: E731
        try:
            if not self.e.ready:
                job.stage = "models"
                while not self.e.ready and not self.e.error:
                    time.sleep(0.5)
                if self.e.error:
                    raise UserError("models_failed", self.e.error)
            if job.url:
                job.stage = "info"
                info = yt_info(job.url)
                job.title = (info.get("title") or "")[:200]
                job.duration = float(info.get("duration") or 0)
                if job.duration > MAX_SECONDS:
                    raise UserError("too_long")
                t = self._lap(job, "info", t)
                job.stage = "download"
                audio_live = yt_stream(info, AUDIO_FMT, job.dir, "audio", cancelled)
                try:  # görüntü aynı anda iner; inen kısmı hemen oynatılabilir
                    job.video = yt_stream(info, VIDEO_FMT, job.dir, "video", cancelled)
                except Exception as exc:
                    log("görüntü seçilemedi:", exc)
                dec = Decoder(audio_live, job.duration)
            else:
                src = job.upload
                job.title = os.path.basename(src).split("_", 1)[-1]
                est = probe_seconds(src)
                if est > MAX_SECONDS:
                    raise UserError("too_long")
                job.duration = est
                dec = Decoder(src, est)
            dec.wait(1)
            t = self._lap(job, "download", t)
            job.stage = "separate"
            audio = os.path.join(job.dir, "clean.ogg")
            enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
                                    "-c:a", "libopus", "-b:a", "96k", "-compression_level", "0", "-frame_duration", "60",
                                    "-ar", "48000", audio], stdin=subprocess.PIPE)
            pieces = Pieces(job)

            def sink(y):
                pieces.write(y)
                enc.stdin.write(np.ascontiguousarray(y.T, dtype=np.float32).tobytes())

            def prog(f):
                job.progress = f
            try:
                self.e.process(dec, job.mode, sink, prog, cancelled)
                job.duration = dec.n / SR
            finally:
                enc.stdin.close()
                enc.wait()
                pieces.close()
            if job.cancel:
                raise UserError("cancelled")
            if enc.returncode != 0:
                raise UserError("encode_failed")
            t = self._lap(job, "separate", t)
            job.stage = "mux"
            video_src = None
            if job.video is not None:
                job.video.wait(1 << 62)
                if job.video.error:
                    log("görüntü inemedi:", job.video.error)
                else:
                    video_src = job.video.path
            elif not job.url and has_video(job.upload):
                video_src = job.upload
            out = os.path.join(job.dir, "kalam.mp4")
            if video_src:
                r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video_src, "-i", audio, "-map", "0:v:0", "-map", "1:a:0",
                                    "-c", "copy", "-movflags", "+faststart", "-shortest", out], capture_output=True, text=True)
                if r.returncode != 0:  # kapsayıcıya sığmayan görüntü biçimi: yeniden kodla (yavaş ama güvenli)
                    log("birleştirme (kopya) başarısız:", r.stderr[-300:])
                    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video_src, "-i", audio, "-map", "0:v:0", "-map", "1:a:0",
                                        "-c:v", "libx264", "-preset", "veryfast", "-c:a", "copy", "-movflags", "+faststart",
                                        "-shortest", out], capture_output=True, text=True)
                job.has_video = r.returncode == 0
            if not job.has_video:
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", audio, "-c", "copy", "-movflags", "+faststart", out],
                               capture_output=True)
            self._lap(job, "mux", t)
            job.progress, job.stage, job.status = 1.0, "done", "done"
            log(f"iş bitti {job.id}: {job.duration / 60:.1f} dk ses · {job.timings} · toplam {sum(job.timings.values()):.1f} sn"
                f" · ilk parça {getattr(job, 'first_piece', '?')} sn")
        except UserError as exc:
            job.status, job.stage, job.error, job.detail = "error", "error", exc.code, exc.detail
            log("iş hatası", job.id, exc.code, exc.detail[:200])
        except Exception as exc:
            job.status, job.stage, job.error, job.detail = "error", "error", "internal", str(exc)[:300]
            log("iş hatası", job.id, traceback.format_exc())
        finally:
            job.cancel = job.cancel or job.status == "error"  # yarım kalan indirmeleri durdur

    def cleanup(self):
        while True:
            time.sleep(600)
            now = time.time()
            with self.lock:
                old = [j for j in self.jobs.values() if now - j.created > KEEP_HOURS * 3600]
                for j in old:
                    self.jobs.pop(j.id, None)
            for j in old:
                shutil.rmtree(j.dir, ignore_errors=True)


class Decoder:
    """ffmpeg ile çözme; çözülen kısım hemen kullanılabilir. Kaynak bir dosya ya da inmekte olan LiveFile olabilir
    (ses inerken çözülür, ekran kartı ilk parçaya indirme bitmeden başlar)."""

    def __init__(self, src, est_seconds: float):
        self.estimate = int(max(est_seconds, 1) * SR)
        self.x = np.zeros((2, self.estimate + 10 * SR), np.float32)
        self.avail, self.done, self.n, self.error = 0, False, 0, None
        self.cv = threading.Condition()
        self.src = src
        threading.Thread(target=self._main, daemon=True).start()

    def _ffmpeg(self, inp):
        lim = os.environ.get("KALAM_TEST_LIMIT_SECONDS")  # yalnız deneme için: sesin başını işle
        return subprocess.Popen(["ffmpeg", "-v", "error", "-i", inp, "-vn"] + (["-t", lim] if lim else []) +
                                ["-f", "f32le", "-ac", "2", "-ar", str(SR), "pipe:1"],
                                stdin=subprocess.PIPE if inp == "pipe:0" else subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def _main(self):
        live = self.src if isinstance(self.src, LiveFile) else None
        err = ""
        if live:
            p = self._ffmpeg("pipe:0")
            threading.Thread(target=self._feed, args=(live, p), daemon=True).start()
            err = self._read(p)
            if p.returncode != 0 and self.avail == 0:  # akıştan çözülemedi: inmesini bekleyip dosyadan dene
                live.wait(1 << 62)
                if live.error:
                    return self._end(f"indirme: {live.error}")
                p = self._ffmpeg(live.path)
                err = self._read(p)
        else:
            p = self._ffmpeg(self.src)
            err = self._read(p)
        if live and live.error and not self.avail:
            return self._end(f"indirme: {live.error}")
        self._end(err if (p.returncode != 0 and self.avail == 0) else None)

    def _feed(self, live, p):
        pos = 0
        try:
            with open(live.path, "rb") as f:
                while True:
                    size = live.wait(pos + (1 << 16))
                    if size > pos:
                        f.seek(pos)
                        b = f.read(size - pos)
                        p.stdin.write(b)
                        pos += len(b)
                    elif live.done:
                        break
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                p.stdin.close()
            except OSError:
                pass

    def _read(self, p):
        rest = b""
        while True:
            b = p.stdout.read(1 << 20)
            if not b:
                break
            b = rest + b
            k = len(b) // 8
            rest = b[k * 8:]
            y = np.frombuffer(b[:k * 8], np.float32).reshape(-1, 2).T
            with self.cv:
                if self.avail + k > self.x.shape[1]:
                    self.x = np.concatenate([self.x, np.zeros((2, max(k, 60 * SR)), np.float32)], 1)
                self.x[:, self.avail:self.avail + k] = y
                self.avail += k
                self.cv.notify_all()
        err = p.stderr.read().decode(errors="replace")
        p.wait()
        return err

    def _end(self, error):
        with self.cv:
            self.n, self.done = self.avail, True
            if error or self.avail == 0:
                self.error = (error or "boş ses")[-300:]
            self.cv.notify_all()

    def wait(self, upto: int):
        with self.cv:
            while not self.done and self.avail < upto:
                self.cv.wait(1)
        if self.error:
            if "indirme:" in self.error:
                raise UserError("youtube_failed", self.error)
            raise UserError("decode_failed", self.error)


def probe_seconds(path: str) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 600.0


def has_video(path: str) -> bool:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=codec_type",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    return "video" in r.stdout


# ====================================================================== web
def make_app(engine: Engine, jobs: Jobs):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def auth(req: Request):
        if PASSWORD and (req.headers.get("x-kalam-key") or req.query_params.get("k") or "") != PASSWORD:
            raise HTTPException(401, "password")

    @app.get("/api/health")
    def health():
        return {"ready": engine.ready, "error": engine.error, "gpu": engine.gpu, "password": bool(PASSWORD),
                "fp16": bool(engine.ready and engine.sep.half)}

    @app.post("/api/jobs")
    async def create(req: Request):
        auth(req)
        body = await req.json()
        try:
            job = jobs.create(url=body.get("url"), mode=body.get("mode", "speech"))
        except UserError as exc:
            return JSONResponse({"error": exc.code}, 400)
        return job.public()

    @app.put("/api/upload")
    async def upload(req: Request):
        auth(req)
        name = re.sub(r"[^\w.\- ()]", "_", req.query_params.get("name", "dosya"))[:120]
        os.makedirs(os.path.join(DATA, "uploads"), exist_ok=True)
        path = os.path.join(DATA, "uploads", uuid.uuid4().hex[:8] + "_" + name)
        size = 0
        with open(path, "wb") as f:
            async for chunk in req.stream():
                size += len(chunk)
                if size > 2 * 1024 ** 3:
                    raise HTTPException(413, "too_big")
                f.write(chunk)
        job = jobs.create(upload=path, mode=req.query_params.get("mode", "speech"))
        return job.public()

    @app.get("/api/jobs/{jid}")
    def status(jid: str, req: Request):
        auth(req)
        job = jobs.jobs.get(jid)
        if not job:
            raise HTTPException(404)
        return job.public()

    @app.post("/api/jobs/{jid}/cancel")
    def cancel(jid: str, req: Request):
        auth(req)
        job = jobs.jobs.get(jid)
        if job:
            job.cancel = True
        return {"ok": True}

    @app.get("/api/jobs/{jid}/piece/{k}")
    def piece(jid: str, k: int, req: Request):
        auth(req)
        job = jobs.jobs.get(jid)
        path = job and os.path.join(job.dir, f"piece_{k:04d}.ogg")
        if not job or not os.path.exists(path):
            raise HTTPException(404)
        return FileResponse(path, media_type="audio/ogg", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/jobs/{jid}/source")
    def source(jid: str, req: Request):
        """Görüntü (sessiz oynatılır): inmekte olan dosyadan, istenen aralık indikçe gönderilir."""
        auth(req)
        job = jobs.jobs.get(jid)
        live = job and job.video
        if not live or live.error:
            raise HTTPException(404)
        if live.total < 0:
            live.wait(1, timeout=20)
        total = live.total if live.total > 0 else None
        if total is None:
            raise HTTPException(404)
        m = re.match(r"bytes=(\d*)-(\d*)", req.headers.get("range", ""))
        start = int(m.group(1)) if m and m.group(1) else 0
        end = min(int(m.group(2)), total - 1) if m and m.group(2) else total - 1
        if start >= total:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{total}"})
        end = min(end, start + (8 << 20) - 1)  # büyük isteği parçala: oynatıcı kalanını yeniden ister

        def body():
            pos = start
            with open(live.path, "rb") as f:
                while pos <= end:
                    size = live.wait(pos + 1, timeout=60)
                    if live.error or size <= pos:
                        return
                    f.seek(pos)
                    b = f.read(min(size, end + 1) - pos)
                    pos += len(b)
                    yield b
        mt = "video/webm" if live.path.endswith(".webm") else "video/mp4"
        return StreamingResponse(body(), status_code=206, media_type=mt, headers={
            "Content-Range": f"bytes {start}-{end}/{total}", "Content-Length": str(end - start + 1),
            "Accept-Ranges": "bytes", "Cache-Control": "no-store"})

    @app.get("/api/jobs/{jid}/{kind}")
    def media(jid: str, kind: str, req: Request):
        auth(req)
        job = jobs.jobs.get(jid)
        if not job or job.status != "done" or kind not in ("kalam.mp4", "kalam.opus"):
            raise HTTPException(404)
        path = os.path.join(job.dir, "kalam.mp4" if kind == "kalam.mp4" else "clean.ogg")
        name = re.sub(r'[\\/:*?"<>|]', "_", job.title or "kalam")[:80] + " (müziksiz)" + os.path.splitext(kind)[1]
        dl = req.query_params.get("dl") == "1"
        return FileResponse(path, media_type="video/mp4" if kind.endswith("mp4") else "audio/ogg",
                            filename=name if dl else None, content_disposition_type="attachment" if dl else "inline")

    app.mount("/", StaticFiles(directory=os.path.join(HERE, "static"), html=True), name="static")
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    engine = Engine()
    jobs = Jobs(engine)
    threading.Thread(target=engine.load, daemon=True).start()
    threading.Thread(target=jobs.cleanup, daemon=True).start()
    import uvicorn
    uvicorn.run(make_app(engine, jobs), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
