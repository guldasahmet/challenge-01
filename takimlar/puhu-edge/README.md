# GeceGör-SAR

**GeceGör-SAR, düşük ışıkta görüntüyü aydınlatıp insan ve araçları tespit eder. GainNet ve YOLOX-S-Lite tek bir ONNX modelinde T3 Gemstone O1 üzerinde çevrimdışı çalışır.**

![Solda kameranın karanlık karesi, sağda kartın aydınlattığı kare ve bulduğu insan ile araç](docs/ornek.jpg)

| Doğruluk | Canlı hız | Ortalama gecikme |
|---|---|---|
| **0,7844** mAP@0.5 | **≈30 FPS** | **45,4 ms** |
| Kartta 85 gerçek düşük ışık fotoğrafı | 640×480 USB kamera | Kamera alımından tespit sonucuna, yayın kapalı |

<sub>Önceki iki modelli sürümden örnekler. Solda girdi, sağda kartta INT8 ile aydınlatılmış kare ve 0,40 eşiğindeki tespitler. Kareler test setinden, yalnız etiketlere bakılarak seçildi (iki sınıfı da içeren en karanlık iki yatay kare). Üstte sürücüye iki kutu çıktı, altta araç kaçırıldı. Fotoğraflar: Fabio Hossri ve aaronisnotcool, CC BY 2.0 ([atıflar](docs/atif.csv)).</sub>

## Problem ve kullanım senaryosu

Gece yapılan arama kurtarma çalışmalarında sıradan bir kameranın görüntüsü çok karanlık kalır. Operatör ekranda neredeyse hiçbir şey seçemez, gündüz fotoğraflarıyla eğitilmiş tespit modelleri de insanları ve araçları kaçırabilir. Termal kamera pahalıdır ve her ekipte bulunmaz.

GeceGör-SAR, sıradan bir USB kameranın görüntüsünü iki aşamada işler:

```
kamera → 640×640 dolgulu kare → 160×160 ortalama havuzlama → GainNet → 640×640 kazanç
       → dolgulu kare × kazanç → kırpma → YOLOX-S-Lite → kutu çözümü ve NMS
```

1. **`gain_net`** küçük kopyaya bakıp her piksel için bir kazanç değeri üretir. Görüntüyü baştan çizmez, yalnızca hangi bölgenin ne kadar aydınlatılacağını söyler. Bu yüzden hızlıdır. Yalnız var olan pikselleri ölçeklediği için sahneye yeni nesne çizemez.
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
sudo bash -c 'set -a; . /opt/t3-edgeai-env; set +a; ./kurulum.sh'
sudo bash -c 'set -a; . /opt/t3-edgeai-env; set +a; python3 src/demo_live.py --web 0.0.0.0:8080'
# Tarayıcıda http://<kart-adresi>:8080
```

Kamera için `kernel-module-uvcvideo` paketi gerekebilir. v2026.3 imajında hazır gelmedi, resmî depodan kuruldu. Görüntü yayını şifresizdir, yalnız güvenilen bir ağda kullanın. Uygulama kamera görüntüsü kaydetmez.

**TIDL başlamazsa:** Denemelerimizde üç açılıştan birinde ikinci C7x çekirdeği haberleşmeyi kuramadı ve oturum açılmadı. Kartı yeniden başlatmak sorunu giderdi. Nedeni bulunamadı. Gerçek hata iletisi `sudo /opt/vision_apps/vx_app_arm_remote_log.out` çıktısındadır. Uygulama bu durumda sessizce CPU'ya geçmez, hatayla durur.

## Model

- **Mimari** — Tek uint8 RGB giriş [1,3,640,640]. GainNet iki ortalama havuzlama adımının ardından 160×160 çözünürlükte kazanç haritasını hesaplar. Harita büyütülür, dolgulu kare ile çarpılır ve değerler [0,1] aralığına kırpılır. YOLOX-S-Lite tespiti 640×640 üzerinde yapar. Çıkışlar üç tespit ızgarası ve gösterim için küçük kazanç haritasıdır.
- **Model biçimi:** ONNX (opset 11) ve bundan derlenmiş TIDL 11.0 INT8 dosyaları
- **Model dosyaları:** Depoda, [`model/`](model) altında: `gecegor.onnx` ve derlenmiş `artifacts.zip`. İndirme gerekmez.
- **Görev türü:** Nesne tespiti, iki sınıf (`Insan`, `Arac`)
- **Başarım metriği ve gerekçesi:** mAP@0.5. Arama kurtarmada öncelik, kişinin veya aracın varlığını ve yaklaşık yerini bulmaktır. Kutunun piksel hassasiyeti ikincildir, bu nedenle 0,5 örtüşme eşiği yeterlidir. Ortalama kesinlik tek bir güven eşiğine bağlı kalmadan hem kaçırılan hem yanlış bulunan hedefleri yansıtır. İki sınıfın eşit ağırlıkla ortalaması, sayıca fazla olan sınıfın sonucu gizlemesini önler.
- **Eğitim verisi:** Open Images V7 resmî eğitim bölümünden 34.877 kare (29.526'sı karanlık, 33.162'sinde insan, 6.767'sinde araç var). Doğrulama için ayrı 400 karanlık kare kullanıldı. Etiketi veya makine tahmini çocuk içeren kareler elendi. Test ve doğrulama karelerinin fotoğrafçılarına ait hiçbir kare eğitimde yoktur. Ayrıntılar [`training/README.md`](training/README.md) içinde.
- **Test verisi:** `test-seti/` içinde 85 gerçek fotoğraf, 105 insan ve 68 araç kutusu. 70 karede en az bir hedef var, 15 kare boştur. İnsan 53, araç 41 karede bulunur. Hepsi parlaklık ölçütünü karşılar (ortalama gri düzey en çok 78, piksellerin en az yarısı 65 veya altında). Yapay karartma ve bulanıklaştırma yoktur. 37 kare Open Images resmî test, 13 kare resmî doğrulama bölümündendir. 35 kare resmî eğitim bölümünden ayrıldı, bu karelerin fotoğrafçılarının tüm kareleri eğitimden çıkarıldı. Kareler model sonuçlarına bakılmadan seçildi. Her aday büyütülüp tek tek incelendi. Yüzü veya plakası seçilebilen, yaşı belirsiz kişi içeren ya da etiketi eksik kareler elendi. Hedef 130 kareydi, uygun karanlık kare kalmadı ve ölçüt gevşetilmedi. Bu yüzden yakından görünen kişiler test setinde azdır. Küçük bir set olduğu için güven aralıkları geniştir. Ağırlık ve eşik seçiminde yalnız doğrulama kümesi kullanıldı.
- **Eğitim süreci:** PyTorch 2 ile tek L4 GPU'da iki aşama: (a) algılayıcının TI ağırlıklarından ince ayarı, (b) aydınlatma ve algılamanın ortak ince ayarı, karelerin bir kısmında ışık yapay olarak azaltılarak. Eğitim karelerindeki eksik kutular YOLOX-x ile tamamlandı, bu ağ karta gitmez. İki aşama yaklaşık 4 saat sürdü. Her aşamanın en iyi ağırlığı doğrulama kümesiyle seçildi. Yolda bulunan dört hata ve düzeltmeleri [`training/`](training/README.md) altındadır.
- **Hızlandırıcıya derleme:** edgeai-tidl-tools `11_00_06_00`, tensor bit = 8, kalibrasyon = 64 karanlık eğitim karesi, 5 iterasyon, accuracy_level = 1. Algılayıcının son dokuz evrişimi ve üç çıktısı 16 bittir, ağırlıklar kanal başına ölçeklenir. Derleme komutları [TIDL kılavuzunda](training/tidl/README.md) yer alır.
- **İş bölümü** — TIDL modelin 212 düğümünün tamamını C7x üzerinde çalıştırır. CPU görüntüyü hazırlar, kutuları çözer ve NMS uygular. Canlı uygulamada iki C7x çekirdeğinde birer model oturumu farklı kareleri paralel işler.
- **Hazır model kullanıldıysa:** Algılayıcı, TI [edgeai-modelzoo](https://github.com/TexasInstruments/edgeai-modelzoo) içindeki COCO ile eğitilmiş `yolox_s_lite` ağırlıklarından başlatıldı. Kendi YOLOX-Tiny modelimiz bu hazır modelin gerisinde kaldığı için bırakıldı. Sınıf çıktısı iki sınıfa indirildi, ağın tamamı bizim verimizle yeniden eğitildi. Eksik etiketleri tamamlamak için Megvii [YOLOX-x](https://github.com/Megvii-BaseDetection/YOLOX) kullanıldı (Apache-2.0). `gain_net` kendi tasarımımızdır, önceki sürümümüzden başladı.

## Sonuçlar

Tüm kart ölçümleri kendi kartımızda alındı. Komut: `sudo python3 olcum/calistir.py --takim puhu-edge`

| 85 test karesi | Insan AP50 | Arac AP50 | mAP@0.5 |
|---|---|---|---|
| **Birleşik model, kart, TIDL INT8** | 0,7824 | 0,7864 | **0,7844** |
| İki ayrı ağ, kart, TIDL INT8 | 0,804 | 0,787 | 0,796 |
| İki ayrı ağ, dizüstü, FP32 | 0,825 | 0,787 | 0,806 |
| Önceki modelimiz, kart, TIDL INT8 | 0,450 | 0,507 | 0,479 |

Aşağıdaki FP32 analizleri ve boyuta göre ölçümler birleşim öncesindeki iki ayrı ağa aittir. Birleşik model dolgu piksellerine de kazanç uygular. FP32 sonucunun %95 güven aralığı 0,735–0,880'dir (1.000 bootstrap tekrarı). Set küçük olduğu için aralık geniştir. Aynı model 400 doğrulama karesinde 0,742 verdi. Test setinde yakından görünen kişiler az olduğundan sahadaki başarım farklı olabilir.

### Hazır modele göre kazanç: karanlık arttıkça büyüyor

Aynı kareler, FP32, mAP@0.5. Işık doğrusal RGB'de azaltıldı, foton ve okuma gürültüsü eklendi. "Hazır model", TI'nin COCO ağırlıklarıdır. Araç sınıfları en yüksek skorla birleştirildi, eğitim yapılmadı.

| Kalan ışık | Hazır model, test | **Bizim sistem, test** | Hazır model, doğrulama | **Bizim sistem, doğrulama** |
|---|---|---|---|---|
| Tamamı (gerçek kare) | 0,799 | **0,806** | 0,706 | **0,742** |
| 1/4 | 0,680 | **0,772** | 0,660 | **0,727** |
| 1/16 | 0,543 | **0,714** | 0,535 | **0,680** |

Gerçek karelerde hazır model bize çok yakındır, testte aradaki fark yalnız 0,007'dir. Işık azaldıkça hazır modelin başarımı hızla düşer, bizim sistem daha yavaş kaybeder. 1/16 ışıkta mAP farkı testte 0,171, doğrulamada 0,145'tir. Eğitimde ışığı azaltılmış kareler kullanılması bunun olası nedenidir, bunu ayrı bir deneyle sınamadık.

### Hız

| Ölçüm | Hız |
|---|---|
| Brio 100, 640×480, canlı tespit | yaklaşık 30 FPS |
| SSH tüneli üzerinden alınan MJPEG yayını | 29,7 FPS |
| 85 fotoğraf, dosya okuma dahil paralel değerlendirme | 21,72 FPS |
| Resmî sonuç dosyası, kareler tek tek | 17,96 FPS |

Yayın kapalıyken 924 kamera karesi işlendi. Kamera ve kuyruk sayaçlarında kayıp görülmedi. İlk 60 kare sonrasında ortalama gecikme 45,4 ms oldu. Bu süre ağ ve tarayıcı gecikmesini içermez. Ayrı bir canlı yayın denemesinde ilk 30 kareden sonraki 210 karenin istemciye geliş hızı ölçüldü. Canlı eşik 0,40, değerlendirme eşiği 0,001. [Ölçüm kayıtları](docs/olcumler/README.md).

Birleşik modele geçince önceki sürüme göre canlı gecikme 114 ms'den 45,4 ms'ye indi. 85 fotoğraftaki mAP@0.5 ise 1,13 yüzde puan düştü. Canlı kullanımda daha düşük gecikme için birleşik modeli seçtik.

### Aydınlatma ağının etkisi

Birleşim öncesindeki aynı algılayıcıyla ham ve aydınlatılmış görüntü karşılaştırıldı (FP32, mAP@0.5).

| Kalan ışık | Doğrulama, ham | Doğrulama, aydınlatılmış | Test, ham | Test, aydınlatılmış |
|---|---|---|---|---|
| Tamamı | 0,741 | 0,742 | 0,800 | 0,806 |
| 1/4 | 0,720 | 0,727 | 0,765 | 0,772 |
| 1/16 | 0,670 | 0,680 | 0,736 | 0,714 |

Aydınlatmanın tespite **anlamlı bir katkısı gösterilemedi**. Doğrulamada en karanlık koşulda 0,010 önde (farkın %95 aralığı −0,000 ile 0,021), testte aynı koşulda 0,022 geride (−0,053 ile 0,008). Tüm karşılaştırmalarda farkın güven aralığı sıfırı içerir. Önceki sürümde aydınlatma tespiti belirgin biçimde bozuyordu, iki ağı birlikte eğitince bu büyük kayıp ortadan kalktı. Ağın asıl işi operatörün karanlık sahneyi görebilmesidir.

### Bilinen sınırlar

- Uzak ve küçük kişiler sık kaçırılır. Doğrulama karelerinde 0,40 eşiğinde, 640 piksellik karede boyu 32 pikselden kısa kişilerin %12'si, 96–256 piksel arasındakilerin %86'sı bulundu.
- Aynı eşikte doğrulamada insan tahminlerinin %71'i, araç tahminlerinin %72'si etiketli bir hedefle örtüştü. Yanlış alarm beklenmelidir.
- Test kareleri fotoğraftır, arama kurtarma görüntüsü değildir. Yüzü seçilebilen yakın kişiler gizlilik nedeniyle test setinde azdır.
- Işığın azaltıldığı ölçümler yapaydır. Gerçek kamera gürültüsü farklı olabilir.
- Ölçümler v2026.3 imajında alındı.

## Demo videosu

Video çekilince buraya eklenecek.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Yarışma süresinde yapılanlar: kazanç haritası ağının tasarımı ve eğitimi, hazır TI algılayıcısının karanlık için ince ayarı ve aydınlatmayla ortak eğitimi, iki ağın tek modelde birleştirilmesi ve iki C7x üzerinde paralel çalıştırılması, karanlık kare seçimi, gizlilik ve fotoğrafçı sızıntısı denetimi içeren veri hattı, INT8 derleme ortamı, dört aşamalı boru hattı ve canlı gösterim.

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
| [TI edgeai-modelzoo](https://github.com/TexasInstruments/edgeai-modelzoo) `yolox_s_lite` | Algılayıcının başlangıç ağırlıkları ve mimarisi | BSD-3-Clause türü ([TI LICENSE.md](https://github.com/TexasInstruments/edgeai-modelzoo/blob/main/LICENSE.md)) |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Megvii) | YOLOX mimarisi; YOLOX-x ile eğitimde eksik etiket tamamlama, karta gitmez | Apache-2.0 |
| [Torchvision Faster R-CNN](https://github.com/pytorch/vision) | Eğitimde etiketsiz bölgeleri bulma, karta gitmez | BSD-3-Clause |
| [OpenCV](https://github.com/opencv/opencv) | Görüntü işleme; eğitim verisinde yüz ve plaka taraması | Apache-2.0 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) (TI sürümü) | Kartta çıkarım | MIT |
| [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools) ve TIDL araçları | INT8 derleme | TI lisans koşulları |
| [ONNX](https://github.com/onnx/onnx), [Requests](https://github.com/psf/requests) | Model dışa aktarma, veri indirme | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch), [NumPy](https://github.com/numpy/numpy) | Eğitim, sayısal işlem | BSD-3-Clause |
