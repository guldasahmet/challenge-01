# Gate 0 — AM67A / J722S

Bu dizinde `./gate0.sh` komutu Ubuntu 22.04 üzerinde x86_64 imajını kurar,
örnek modeli üretir, derler ve aynı girdiyi CPU ve TIDL ile çalıştırır.
Her çalıştırma yeni bir `run-*/` dizinine yazar. Bu dizindeki `gate0.log`
ölçümleri, `tempDir/` TI ara dosyalarını, `gate0/` aktarılabilir sonuçları içerir.
Emülasyon gecikmesi kart performansını göstermez.

## Başka bir modeli derleme

Model ve kalibrasyon verilerini bu dizine koyun. Çıktı dizini boş olmalı.

```bash
docker build -t puhu-tidl:11.0.6 .
docker run --rm --network none --shm-size=2g --user "$(id -u):$(id -g)" \
  -v "$PWD:/work" puhu-tidl:11.0.6 derle.py \
  --model x.onnx --cikti sonuc --kalibrasyon veri --bit 8
```

Tek, sabit boyutlu float32 giriş desteklenir. Kalibrasyon için modelin
beklediği ön işlemleri uyguladığınız gerçek örnekleri kullanın. Betik
ortalama çıkarmaz ve ölçekleme yapmaz. Tek bir `.npy` veya alfabetik
sırada okunan `.npy` dosyalarının dizini kabul edilir. Örneğin giriş
`(1,3,224,224)` ise dosya `(3,224,224)`, `(N,3,224,224)` veya
`(N,1,3,224,224)` olabilir. Tüm örnekler kullanılır. Varsayılan
`--iterasyon 5` değeridir.

Örnek model opset 13 kullanır. Rastgele sayı üreteci tohumu 722'dir.
Sekiz sentetik kalibrasyon örneği ve ayrı bir sınama girdisi yalnızca
derleme zincirini sınar. Derleyici ONNX şekil çıkarımını uygular.
TI 11'de bu iki düğümlü modelin niceleme aşamasında takılmasını önlemek
için `advanced_options:add_data_convert_ops=3` seçilmiştir. Varsayılan
Docker paylaşımlı belleği yetersiz kaldığından 2 GiB kullanılır.

## Kart üzerinde çalıştırma

`calistir_artifact.py` ile `gate0/` dizinini birlikte kullanın. Kartın
TIDL destekli ONNX Runtime ortamında aşağıdaki komutu çalıştırın.

```bash
python3 calistir_artifact.py --model gate0/model.onnx --artifacts gate0/artifacts \
  --girdi gate0/input.npy --provider TIDLExecutionProvider --cikti gate0/kart.npy
```

İlk çalışma ısınma içindir. Ardından varsayılan olarak 10 çalışmanın
ortalama süresi yazdırılır. Ek çıktılar dosya adına _1, _2 eklenerek kaydedilir.
CPU karşılaştırması için `gate0/cpu.npy`, ana makine emülasyonu için
`gate0/tidl.npy` kullanılır. Derlemede ve çalıştırmada ONNX Runtime
grafik iyileştirmeleri kapalıdır. Aynı ONNX dosyasını kullanın.
