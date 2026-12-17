# Ölçüm kayıtları

| Dosya | İçerik |
|---|---|
| `kart_test_seti.json` | Resmî değerlendirme komutunun kart çıktısı, INT8, yayımlanan 130 kare |
| `kart_bulaniksiz.json` | Aynı karelerin bulanıksız asıllarında kart sonucu, INT8. Kareler gizlilik nedeniyle yayımlanmaz |
| `kart_hiz.json` | `src/olc.py --saniye 40 --esik 0.4`, tek test karesiyle C7x ve CPU süreleri |
| `ablasyon_fp32.json` | Dizüstünde dört sistemin AP50 değerleri ve %95 aralıkları |
| `isik_fp32.json` | Işık yapay olarak azaltıldığında AP50. Anahtar, kalan ışık oranıdır |

Canlı kamera hızı 40 saniyelik koşularda, boru hattı aşamalarının çağrı aralığından ölçüldü: izleyici yokken 29,9 FPS, bir izleyici varken 29,4 FPS.
