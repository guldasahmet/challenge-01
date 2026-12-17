# GeceGör-SAR

**Karanlık kamera görüntüsünü aydınlatan, ardından insan ve araçları bulan iki yapay zekâ ağı. İkisi de T3 Gemstone O1'in C7x hızlandırıcılarında, internetsiz ve gerçek zamanlı çalışır.**

![Solda kameranın karanlık karesi, sağda kartın aydınlattığı kare ve bulduğu insan ile araç](docs/ornek.jpg)

| Doğruluk | Canlı hız | Hızlandırıcı kazancı |
|---|---|---|
| **0,589** mAP@0.5 | **29,9 FPS** | **189 kat** |
| 130 gerçek, düşük parlaklıklı fotoğraf, kartta INT8. Aynı karelerin yayımlanmayan bulanıksız asıllarında **0,437** | USB kamera, 640×480, yayın izlenmezken | Algılayıcı: C7x 24,4 ms, CPU 4.624 ms |

<sub>Solda girdi, sağda karttaki INT8 çıktı. Kareler test setindendir, baş bölgeleri bilerek bulanıklaştırılmıştır. Fotoğraflar: Charlie Kaijo ve ANDRA Drag Racing, CC BY 2.0 ([atıflar](docs/atif.csv)).</sub>

## Problem ve kullanım senaryosu

Gece yapılan arama kurtarma çalışmalarında sıradan bir kameranın görüntüsü çok karanlık kalır. Operatör ekranda neredeyse hiçbir şey seçemez, gündüz fotoğraflarıyla eğitilmiş tespit modelleri de insanları ve araçları kaçırabilir. Termal kamera pahalıdır ve her ekipte bulunmaz.

GeceGör-SAR, sıradan bir USB kameranın görüntüsünü iki aşamada işler:

```
kamera → 160×160 küçük kopya → gain_net (C7x) → 640×640 kazanç haritası
       → 640×640 kare × kazanç haritası → detector (C7x) → kutular → NMS
```

1. **`gain_net`** küçük kopyaya bakıp her piksel için bir kazanç değeri üretir. Görüntüyü baştan çizmez, yalnızca hangi bölgenin ne kadar aydınlatılacağını söyler. Bu yüzden hızlıdır ve görüntüde olmayan ayrıntı uydurmaz.
2. **`detector`** aydınlatılmış karede iki sınıfı bulur: `Insan` ve `Arac`.

Uygulamanın kartta çalışmasının nedeni sahadaki koşullardır. Afet bölgesinde internet çoğu zaman yoktur, görüntü aktarımı gecikme ekler. Çıkarım kartta yapıldığı için görüntüyü dışarıdaki bir sunucuya göndermek gerekmez. İsteğe bağlı canlı yayın görüntüyü yalnız yerel ağa açar.

Bu bir yardımcı araçtır. Tespit edilmemesi bölgede kimse olmadığı anlamına gelmez.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A, iki C7x-MMA hızlandırıcı)
- **Kamera:** Logitech Brio 100, USB (UVC), 640×480 MJPG, 30 FPS
- **Ekran:** gerekmez. Canlı görüntü ağdaki bir tarayıcıdan izlenir.

Kamera kartın USB-A girişine takılır, kart ağa Ethernet ile bağlanır. Başka bağlantı veya harici donanım yoktur. Karanlıkta kamera pozlamayı uzatıp hızını düşürdüğü için uygulama çalışırken değişken kare hızını kapatır, çıkarken eski ayarı geri yükler.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0. Aşağıdaki ölçümler **v2026.3** imajı ve t3-gem-o1-edgeai 11.0-3 ile SD karttan alındı. v2026.1 üzerinde ayrıca denenmedi.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. Değerlendirme için ek `pip` veya `apt` paketi gerekmez. TIDL root yetkisi ister.

```bash
# Kurulum ve test-seti/ ile değerlendirme (repo kök dizininden)
sudo python3 olcum/calistir.py --takim puhu-edge
```

Canlı gösterim için:

```bash
cd takimlar/puhu-edge
# model/indir.txt içindeki üç dosyayı model/ altına indirin, sonra:
sudo bash -c 'set -a; . /opt/t3-edgeai-env; set +a; ./kurulum.sh'
sudo bash -c 'set -a; . /opt/t3-edgeai-env; set +a; python3 src/demo_live.py --web 0.0.0.0:8080'
# Tarayıcıda http://<kart-adresi>:8080
```

Kamera için `kernel-module-uvcvideo` paketi gerekebilir. v2026.3 imajında hazır gelmedi, resmî depodan kuruldu. Görüntü yayını şifresizdir, yalnız güvenilen bir ağda kullanın. Uygulama kamera görüntüsü kaydetmez.

**TIDL başlamazsa:** Denemelerimizde üç açılıştan birinde ikinci C7x çekirdeği haberleşmeyi kuramadı ve oturum açılmadı. Kartı yeniden başlatmak sorunu giderdi. Nedeni bulunamadı. Gerçek hata iletisi `sudo /opt/vision_apps/vx_app_arm_remote_log.out` çıktısındadır. Uygulama bu durumda sessizce CPU'ya geçmez, hatayla durur.

## Model

- **Mimari:** `gain_net` 17 düğümlü küçük evrişimli ağ, girdi 1×3×160×160, çıktı 1×3×640×640. `detector` YOLOX-Tiny türevi (5,0 milyon parametre, 7,3 GMAC), ReLU6 etkinleştirmeli, girdi 1×3×640×640, çıktılar 80, 40 ve 20 hücrelik üç ızgara. Çarpma, kutu çözümü ve NMS ağların dışındadır.
- **Model biçimi:** ONNX (opset 11) ve bunlardan derlenmiş TIDL 11.0 INT8 dosyaları
- **Model dosyaları:** HuggingFace'te. Adresler ve SHA256 özetleri [`model/indir.txt`](model/indir.txt) içinde.
- **Görev türü:** Nesne tespiti, iki sınıf (`Insan`, `Arac`)
- **Başarım metriği ve gerekçesi:** mAP@0.5. Arama kurtarmada öncelik, kişinin veya aracın varlığını ve yaklaşık yerini bulmaktır. Kutunun piksel hassasiyeti ikincildir, bu nedenle 0,5 örtüşme eşiği yeterlidir. Ortalama kesinlik tek bir güven eşiğine bağlı kalmadan hem kaçırılan hem yanlış bulunan hedefleri yansıtır. İki sınıfın eşit ağırlıkla ortalaması, sayıca fazla olan sınıfın sonucu gizlemesini önler.
- **Eğitim verisi:** Open Images V7 resmî eğitim bölümünden 15.000 kare (13.296'sında insan, 3.773'ünde araç var, 13.128'i karanlık). Doğrulama için ayrı 400 karanlık kare kullanıldı. Etiketi veya makine tahmini çocuk içeren kareler elendi. Kareler YOLO biçiminde etiketlidir. Ayrıntılar [`training/README.md`](training/README.md) içinde.
- **Test verisi:** `test-seti/` içinde 130 gerçek fotoğraf, 266 insan ve 129 araç kutusu. Hepsi parlaklık ölçütünü karşılar (ortalama gri düzey en çok 78, piksellerin en az yarısı 65 veya altında). Çoğu gece veya loş ortamdır, birkaçı koyu nesnelerin kadrajı doldurduğu gündüz karesidir. Yapay karartma yoktur. Kişilerin başları, seçilebilen yüzler ve plakalar bulanıklaştırıldı. Kareler Open Images V7'nin resmî doğrulama ve test bölümlerinden gelir, eğitimde kullanılmadı, fotoğrafçıları da eğitim kümesinden çıkarıldı. 210 adayın tümü tek tek incelendi, gizlilik, yaş belirsizliği, etiket eksiği veya gerçekte karanlık olmama nedeniyle 79'u elendi. Ağırlık ve eşik seçiminde yalnız doğrulama kümesi kullanıldı. Aşağıda anlatılan bulanıklık hatası ise test karelerinin bulanıksız asıllarında fark edildi.
- **Eğitim süreci:** PyTorch 2 ile tek T4 GPU'da üç aşama: (a) algılayıcı, (b) kazanç ağı, etiketsiz pozlama ve yapı kayıplarıyla, (c) ikisinin ortak ince ayarı. Her aşamanın en iyi ağırlığı doğrulama kümesiyle seçildi. Teslim edilen ağırlık üç koşunun sonucudur. Son iki koşu 141 ve 93 dakika sürdü, ikisi de bir öncekinin ağırlıklarından başladı. İlk koşuda kayıp maskesindeki bir hata sahte araç tespitlerine yol açtı. İkinci koşuda ağın insanı değil, gizlilik için bulanıklaştırılan başı öğrendiğini gördük ve bulanıksız karelerle yeniden eğittik. İki hatanın tanısı, kod ve komutlar [`training/`](training/README.md) altındadır.
- **Hızlandırıcıya derleme:** edgeai-tidl-tools `11_00_06_00`, tensor bit = 8, kalibrasyon = 64 eğitim karesi, 5 iterasyon, accuracy_level = 1. Algılayıcının son dokuz evrişimi ve üç çıktısı 16 bittir. Bu seçim ara modelde nicemleme kaybını 3,3 puandan 0,9 puana indirdi, süre yaklaşık aynı kaldı. Docker ortamı ve komutlar [`training/tidl/`](training/tidl/README.md) altındadır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Evrişim katmanlarının tamamı C7x-MMA'da çalışır: `gain_net` 17/17, `detector` 188/188 düğüm. CPU'ya düşen katman yoktur. Ön işlem, kazanç çarpımı, kutu çözümü ve NMS A53 çekirdeklerinde yapılır. `gain_net` ve `detector` iki ayrı C7x çekirdeğine atanır. Boru hattında aynı anda çalışırlar. Paralel ve sıralı çalışmanın sonuçları 130 test karesinde birebir aynı çıktı.
- **Hazır model kullanıldıysa:** Algılayıcının omurgası, resmî [YOLOX-Tiny](https://github.com/Megvii-BaseDetection/YOLOX) COCO ağırlıklarıyla başlatıldı (proje lisansı Apache-2.0). Adı ve boyutu uyan katmanlar aktarıldı, giriş katmanı ve iki sınıflı çıkış yeniden eğitildi. `gain_net` sıfırdan eğitildi.

## Sonuçlar

Tüm kart ölçümleri kendi kartımızda alındı. Komut: `sudo python3 olcum/calistir.py --takim puhu-edge`

| 130 kare | Insan AP50 | Arac AP50 | mAP@0.5 |
|---|---|---|---|
| **Kart, TIDL INT8, yayımlanan test seti** | 0,690 | 0,488 | **0,589** |
| Dizüstü, FP32, yayımlanan test seti | 0,699 | 0,526 | 0,613 |
| Kart, TIDL INT8, aynı karelerin bulanıksız asılları | 0,334 | 0,539 | 0,437 |
| Dizüstü, FP32, aynı karelerin bulanıksız asılları | 0,336 | 0,582 | 0,459 |

**Sahadaki başarım için son iki satıra bakın.** Yayımlanan karelerde başlar gizlilik için bulanıktır ve bu bulanıklık ağın insanı bulmasını kolaylaştırır. Bulanıksız asılları gizlilik nedeniyle yayımlamıyoruz, bu yüzden o iki satır repodan tekrar üretilemez. FP32 değerlerinin %95 güven aralıkları sırasıyla 0,56–0,68 ve 0,40–0,53'tür (1.000 bootstrap tekrarı). Model seçimi 400 bulanıksız doğrulama karesiyle yapıldı, aynı model orada 0,438 verdi.

### Hız

| Aşama | C7x ile | Yalnız CPU |
|---|---|---|
| `gain_net` | 10,6 ms | 187 ms |
| `detector` | 24,4 ms | 4.624 ms |

| Koşul | Sonuç |
|---|---|
| **Canlı kamera 640×480, boru hattı** | **29,9 FPS** |
| Canlı kamera, yayın tarayıcıdan izlenirken çıkarım hızı | 29,4 FPS |
| Test seti, dosya okuma dahil boru hattı | 18,2 FPS |
| Test seti, kareler tek tek (`sonuc.json` içindeki `fps`) | 10,9 FPS |
| Test seti, kare başına gecikme | ortalama 91,3 ms, p95 101,4 ms |

Canlı hızı kamera sınırlar. Test seti daha yavaştır, çünkü kareler daha büyüktür ve AP hesabı için 0,001 güven eşiği kullanılır. Canlı gösterimde eşik 0,40'tır, doğrulama kümesinde 0,20, 0,30 ve 0,40 arasından seçildi. İzleyici yokken canlı gösterim dört A53 çekirdeğinin yaklaşık yarısını ve 305 MiB bellek kullandı. Ham ölçümler [`docs/olcumler/`](docs/olcumler) altındadır.

### Aydınlatma ağının etkisi

Aynı 130 kare, FP32, mAP@0.5. İkinci satır, ayrı eğitilmiş iki ağın art arda bağlanmasıdır.

| Sistem | Yayımlanan kareler | Bulanıksız asılları |
|---|---|---|
| Yalnız algılayıcı, ham görüntü | 0,608 | 0,430 |
| Aydınlatma + algılayıcı, ortak eğitim yok | 0,479 | 0,441 |
| **Aydınlatma + algılayıcı, ortak eğitimli** | **0,613** | **0,459** |

Aydınlatmanın tespite katkısı **küçüktür ve her kümede görülmez**. Ortak eğitimli sistem, yalnız algılayıcıya göre bulanıksız test karelerinde 0,029 daha iyi sonuç verdi (farkın %95 aralığı 0,009–0,048). Yayımlanan karelerde ise fark ölçüm belirsizliğinin içindedir, doğrulama kümesinde 0,433'e karşı 0,438'dir. Ortak eğitim ek ince ayar da içerdiği için kazancın tamamı aydınlatmaya bağlanamaz. Işığı yapay olarak sekizde bire indirdiğimizde iki sistem yayımlanan karelerde 0,454 ve 0,450, bulanıksızlarda 0,351 ve 0,345 verdi. Arada ölçülebilir fark yoktur.

Ağın asıl kazancı operatörün sahneyi görebilmesidir. Ortak eğitim, bu görüntüyü doğruluk kaybetmeden kullanmayı sağladı.

### Bilinen sınırlar

- Kadrajı dolduran araçlarda güven düşer, bazen üst üste iki kutu çıkar.
- Uzak ve küçük kişiler sık kaçırılır. Bulanıksız doğrulama karelerinde 0,40 eşiğinde, 640 piksellik karede 96 pikselden kısa kişilerin %14'ü, 256 pikselden uzun kişilerin %63'ü bulundu.
- Aynı eşikte insan kutularının yaklaşık %59'u, araç kutularının %54'ü etiketli bir hedefle örtüştü. Yanlış alarm beklenmelidir.
- Test kareleri fotoğraftır, arama kurtarma görüntüsü değildir.
- Ölçümler v2026.3 imajında alındı.

## Demo videosu

Video çekilince buraya eklenecek.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Yarışma süresinde yapılanlar: kazanç haritası ağının tasarımı ve eğitimi, YOLOX-Tiny'nin C7x'e uygun hâle getirilmesi, iki ağın iki ayrı C7x çekirdeğine dağıtılması, karanlık kare seçimi ve gizlilik filtresi içeren veri hattı, INT8 derleme ortamı, dört aşamalı boru hattı ve canlı gösterim.

### Sıradaki adım

Finale kalırsak hedef takibi ve pan-tilt kafasının motor kontrolünü de aynı kartta çalıştırmayı planlıyoruz. Bu bölüm henüz yapılmadı ve teslime dahil değildir.

## Kullanılan yapay zekâ araçları

- **Claude Code (Anthropic):** planlama, kod inceleme ve düzeltme, kart üzerindeki kurulum ve ölçümler, test karelerinin elemesi, dokümantasyon.
- **OpenAI Codex:** eğitim hattı, kart uygulaması ve derleme betiklerinin ilk sürümleri, testler ve kod denetimi.
- **Google Gemini:** eğitim kodunun denetimi ve teknik araştırma.

Bu araçlar geliştirmede kullanıldı. Uygulama çalışırken hiçbir dış hizmete bağlanmaz.

## Takım ve lisans

- **Takım:** Puhu Edge
- **Takım Kaptanı:** [guldasahmet](https://github.com/guldasahmet)
- **Üyeler:** eklenecek
- **Danışman:** eklenecek
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

| Ad | Kullanım | Lisans |
|---|---|---|
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) etiketleri, Google LLC | Eğitim ve test | CC BY 4.0 |
| Open Images V7 fotoğrafları | Eğitim ve test | CC BY 2.0 olarak listeleniyor. Test karelerinin atıfları [`docs/atif.csv`](docs/atif.csv) içinde |
| [YOLOX-Tiny](https://github.com/Megvii-BaseDetection/YOLOX) | Başlangıç ağırlıkları, mimari | Apache-2.0 |
| [Torchvision Faster R-CNN](https://github.com/pytorch/vision) | Eğitimde etiketsiz bölgeleri bulma, karta gitmez | BSD-3-Clause |
| [OpenCV](https://github.com/opencv/opencv) | Görüntü işleme, yüz ve plaka bulanıklaştırma | Apache-2.0 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) (TI sürümü) | Kartta çıkarım | MIT |
| [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools) ve TIDL araçları | INT8 derleme | TI lisans koşulları |
| [ONNX](https://github.com/onnx/onnx), [Requests](https://github.com/psf/requests) | Model dışa aktarma, veri indirme | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch), [NumPy](https://github.com/numpy/numpy) | Eğitim, sayısal işlem | BSD-3-Clause |
