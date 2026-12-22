# Kalam — müziği kaldırır, konuşmayı korur

YouTube videolarındaki ve telefondaki videolardaki müziği, **tamamen telefonun içinde** kaldıran Android uygulaması
(test sürümü 0.5.0).

## YouTube linkiyle (Colab, ekran kartında hızlı sunucu)

Defteri açın: **https://colab.research.google.com/github/KomutanLeo/wesam/blob/main/Kalam_Colab.ipynb**

1. Üst menü **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU → Kaydet**.
2. Hücrenin solundaki **▶** düğmesine basın (ilk çalıştırma 2–4 dakika).
3. En altta çıkan `https://….trycloudflare.com` bağlantısını gönderin. Açan kişi YouTube linkini yapıştırır,
   **Müziği kaldır**'a basar; ilk bölüm temizlenince video oynamaya başlar, gerisi izlerken temizlenir; bitince indirilebilir. Colab sekmesi açık kaldığı sürece çalışır;
   her çalıştırmada bağlantı değişir.

Zincir telefondaki "Temiz" ile aynıdır (MDX-Net 9482 → Spleeter → Silero VAD), ekran kartında toplu çalışır.
Sunucu kodu: `sunucu/kalam_hizli.py`.

### Android uygulamasıyla (0.5.0)

Uygulama aynı sunucuyu kendi içinde açar (aynı hız, izlerken temizleme). Colab'da ▶'e bastıktan sonra çıkan linki
telefonda açıp **«Kalam uygulamasında aç»**a dokunun; uygulama sunucuyu hatırlar. Sonra YouTube'da **Paylaş → Kalam**
dediğinizde video doğrudan sunucuda temizlenmeye başlar. Colab kapalıyken uygulama videoyu telefonda (yavaş) işler.

## Tarayıcıda dene, dosya yükleyerek (kurulum yok)

**https://komutanleo.github.io/wesam/** — Chrome'da açın, video ya da ses dosyası seçin. İşlem tarayıcının içinde,
sizin bilgisayarınızda yapılır; dosya hiçbir yere yüklenmez. Ekran kartı (WebGPU) olan bilgisayarlarda hızlıdır.
Web sürümünde YouTube bağlantısı yoktur (tarayıcı YouTube'dan indiremez).

## Android uygulamasını indir

**[Kalam.apk](https://github.com/KomutanLeo/wesam/raw/main/Kalam.apk)** — Android 10 veya üzeri, 64-bit telefon.

## Kurulum

1. Yukarıdaki bağlantıya telefondan dokunun ve dosyayı indirin.
2. İnen dosyayı açın. Telefon "bilinmeyen uygulamalar" izni isterse verin; Play Protect uyarırsa "Yine de yükle".
3. Uygulamayı açıp dili seçin.

## Kullanım

- YouTube'da videoda **Paylaş → Kalam**, sonra **Müziği kaldır**.
- İlk saniyeler temizlenince izleme başlar, gerisi siz izlerken temizlenir.
- Bitince müziksiz video galeride **Movies/Kalam** klasörüne kaydedilir.

## Bilinmesi gerekenler

- Test sürümüdür; hata olursa uygulamayı yeniden açın: ana ekranda çıkan kırmızı kutudaki metni kopyalayıp gönderin.
- Hız telefona bağlıdır. Orta seviye telefonlarda 14 dakikalık bir video birkaç dakika sürebilir.
- Şarkılardaki şarkı sesi kalabilir.
