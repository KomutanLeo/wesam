#@title ▶ Kalam'ı başlat (hızlı sunucu) { display-mode: "form" }
#@markdown **Önce:** Çalışma zamanı → Çalışma zamanı türünü değiştir → **T4 GPU** → Kaydet. Sonra soldaki ▶ düğmesine basın.
PAROLA = ""  #@param {type:"string"}
#@markdown ↑ İsteğe bağlı: yazarsanız bağlantıyı yalnız parolayı bilenler kullanabilir.

import html, os, re, subprocess, sys, threading, time, urllib.request, json

BASE = "https://raw.githubusercontent.com/KomutanLeo/wesam/main/sunucu/"
FILES = ["kalam_hizli.py", "static/index.html", "static/app.js", "static/i18n.js", "static/style.css"]
APP, PORT, LOG = "/content/kalam_hizli", 8000, "/content/kalam_hizli.log"


def adim(n, msg):
    print(f"\n[{n}/4] {msg}", flush=True)


def saglik():
    try:
        return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=5))
    except Exception:
        return None


def log_sonu(n=25):
    try:
        return "".join(open(LOG, encoding="utf-8", errors="replace").readlines()[-n:])
    except OSError:
        return ""


adim(1, "Ekran kartı ve kurulum (1-2 dk)")
try:
    g = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    gpu = g.stdout.strip() if g.returncode == 0 else ""
except (FileNotFoundError, subprocess.TimeoutExpired):
    gpu = ""
print("   GPU:", gpu or "YOK — Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU seçip yeniden çalıştırın (GPU'suz çok yavaş).")
subprocess.run(["pkill", "-f", "kalam_hizli.py"], capture_output=True)
subprocess.run(["pkill", "-f", "kalam --host"], capture_output=True)
subprocess.run(["pkill", "-f", "cloudflared tunnel"], capture_output=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "onnx2torch", "onnxruntime", "soxr", "fastapi", "uvicorn",
                    "yt-dlp[default]", "deno"], capture_output=True, text=True)
if r.returncode != 0:
    print(r.stderr[-2000:])
    raise SystemExit("Kurulum başarısız. Çalışma zamanını yeniden başlatıp tekrar deneyin.")
for f in FILES:
    os.makedirs(os.path.dirname(os.path.join(APP, f)), exist_ok=True)
    urllib.request.urlretrieve(BASE + f + f"?t={int(time.time())}", os.path.join(APP, f))
print("   tamam")

adim(2, "Sunucu başlatılıyor, modeller hazırlanıyor (ilk sefer 1-2 dk)")
env = dict(os.environ, KALAM_DATA="/content/kalam_data", KALAM_MODELS="/content/kalam_models", KALAM_PASSWORD=PAROLA,
           PYTHONUNBUFFERED="1")


def sunucu_baslat():
    return subprocess.Popen([sys.executable, os.path.join(APP, "kalam_hizli.py"), "--port", str(PORT)], cwd=APP, env=env,
                            stdout=open(LOG, "a"), stderr=subprocess.STDOUT)


sunucu = sunucu_baslat()
t0 = time.time()
while time.time() - t0 < 600:
    h = saglik()
    if h and (h.get("ready") or h.get("error")):
        break
    if sunucu.poll() is not None:
        print(log_sonu())
        raise SystemExit("Sunucu başlatılamadı (yukarıdaki kayda bakın).")
    print(".", end="", flush=True)
    time.sleep(3)
print()
h = saglik() or {}
if h.get("ready"):
    print(f"   hazır ({int(time.time() - t0)} sn) · {h.get('gpu') or 'GPU yok'} · {'fp16' if h.get('fp16') else 'fp32'}")
else:
    print(log_sonu())
    raise SystemExit("Modeller yüklenemedi: " + str(h.get("error")))

adim(3, "Paylaşılabilir bağlantı hazırlanıyor")


def tunel_baslat():
    cf = "/content/cloudflared"
    if not os.path.exists(cf):
        urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", cf)
        os.chmod(cf, 0o755)
    p = subprocess.Popen([cf, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    found, t = None, time.time()
    for line in p.stdout:
        m = re.search(r"https://[-a-z0-9]+\.trycloudflare\.com", line)
        if m:
            found = m.group(0)
            break
        if time.time() - t > 90:
            break
    threading.Thread(target=lambda: [None for _ in p.stdout], daemon=True).start()
    if found:  # yeni adres internette tanınana kadar bekle (erken açılırsa telefon "ulaşılamadı" sonucunu saklar)
        for _ in range(40):
            try:
                if urllib.request.urlopen(found + "/api/health", timeout=10).status == 200:
                    break
            except Exception:
                pass
            print(".", end="", flush=True)
            time.sleep(3)
        print()
        time.sleep(3)
    return p, found


def goster(u):
    from IPython.display import HTML, display
    display(HTML(
        f'<div style="font:16px system-ui;margin:12px 0"><a href="{html.escape(u)}" target="_blank" rel="noopener" '
        f'style="display:inline-block;padding:14px 22px;background:#127c6f;color:#fff;border-radius:12px;text-decoration:none;'
        f'font-weight:700">Kalam\'ı aç</a><div style="margin-top:10px;word-break:break-all">Sponsora gönderilecek bağlantı: '
        f'<b>{html.escape(u)}</b></div><div style="margin-top:6px;color:#666">Bu Colab sekmesi açık kaldığı sürece çalışır. '
        f'Kalam uygulaması için: bu linki telefonda açıp <b>«Kalam uygulamasında aç»</b>a dokunun.</div></div>'))


tunel, url = tunel_baslat()
if url:
    goster(url)
else:
    print("   ⚠️  Bağlantı alınamadı; hücreyi yeniden çalıştırın.")

adim(4, "Çalışıyor. Biten işler aşağıda görünür (durdurmak için ■).")
try:
    seen = 0
    while True:
        time.sleep(5)
        lines = open(LOG, encoding="utf-8", errors="replace").readlines()
        for line in lines[seen:]:
            if "iş bitti" in line or "iş hatası" in line:
                print("  ", line.strip()[:400])
        seen = len(lines)
        if sunucu.poll() is not None:
            print("⚠️  Sunucu durdu, yeniden başlatılıyor…", log_sonu(8))
            sunucu = sunucu_baslat()
        if tunel.poll() is not None:
            print("⚠️  Bağlantı koptu, yenisi alınıyor (yeni bağlantıyı yeniden göndermeniz gerekir)…")
            tunel, url = tunel_baslat()
            if url:
                goster(url)
except KeyboardInterrupt:
    for p in (sunucu, tunel):
        p.terminate()
    print("Durduruldu.")
