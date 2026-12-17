# Ölçüm kayıtları

| Dosya | İçerik |
|---|---|
| `kart_test_seti.json` | Resmî değerlendirme komutunun kart çıktısı, INT8, 85 test karesi |
| `kart_hiz.json` | `src/olc.py --saniye 40 --esik 0.4`, tek test karesiyle C7x ve CPU süreleri |
| `fp32.json` | Dizüstünde FP32 sonuçlar. `val` 400 doğrulama karesi, `test` 85 test karesi. AP50 ve %95 aralıkları (1.000 bootstrap), aydınlatmalı ve aydınlatmasız fark, ışığın 1/4 ve 1/16'ya indirildiği ölçümler, eşik başına kesinlik ve duyarlılık, hedef boyuna göre duyarlılık, eğitilmemiş hazır TI modelinin sonuçları |

`fp32.json` içinde `ana` yalnız algılayıcı eğitiminin, `ortak` teslim edilen ortak eğitimin ağırlıklarıdır. `ham` aydınlatmasız, `iyi` aydınlatılmış girdidir. Boy aralıkları 640 piksellik karede piksel cinsindendir. Her değer `[oran, hedef sayısı]` biçimindedir.

Canlı kamera hızı 40 saniyelik koşuda `src/demo_live.py` çıktısındaki saniyelik kare sayılarından ölçüldü. Algılayıcı iki çekirdekte iki oturumla ortalama 28,0 FPS, kameradan gösterime gecikme 114 ms. Tek oturumla 22,0 FPS ve 98 ms. Yayın izlenmiyordu.
